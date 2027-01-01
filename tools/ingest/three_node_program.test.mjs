import test from 'node:test';
import assert from 'node:assert/strict';
import * as THREE from '../../upstream/three.js/build/three.webgpu.js';
import {createThreeNodePrograms, hasThreeNodeProgram, hasThreeNativeTexture} from './three_node_program.mjs';
import {SunLight, SunLightNode} from './fixtures/three_sun_light.mjs';
import {inspectThreeLightingContext} from './three_node_passes.mjs';
import {createGpuProgramGeometry, programGeometrySnapshot} from './gpu_buffer_geometry.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';
import {createThreeNodeBundles} from './three_node_bundles.mjs';
import SourceWebGPUAttributeUtils from '../../upstream/three.js/src/renderers/webgpu/utils/WebGPUAttributeUtils.js';
import SourceRenderObject from '../../upstream/three.js/src/renderers/common/RenderObject.js';
const N = THREE.TSL;
function rig(t, options = {}) {
  const frame = new THREE.NodeFrame();
  const renderer = {library: new THREE.StandardNodeLibrary(), contextNode: N.context(),
    debug: {diagnostics: {keywords: false}}, depth: true, lighting: {enabled: true},
    backend: {hasFeature: () => false, utils: {getTextureSampleData: () => ({samples: 1, primarySamples: 1, isMSAA: false})},
      capabilities: {getUniformBufferLimit: () => renderer._device?.limits?.maxUniformBufferBindingSize ?? 65536}},
    hasFeature: () => false, getRenderTarget: () => null,
    getMRT: () => null, currentSamples: 1, _nodes: {nodeFrame: frame}, info: {calls: 1}};
  const owner = createThreeNodePrograms({three: THREE, renderer, ...options}); t.after(() => owner.dispose());
  const material = new THREE.MeshBasicNodeMaterial();
  const tint = N.uniform(new THREE.Color(.25, .5, .75)).setName('testTint');
  const shift = N.uniform(.125).setName('testShift');
  material.colorNode = tint; material.positionNode = N.positionLocal.add(N.vec3(shift, 0, 0));
  const object = new THREE.Mesh(new THREE.PlaneGeometry(), material), scene = new THREE.Scene(); scene.add(object);
  const camera = new THREE.PerspectiveCamera(60, 1, .1, 100);
  camera.coordinateSystem = THREE.WebGPUCoordinateSystem; camera.position.z = 4; camera.updateProjectionMatrix();
  scene.updateMatrixWorld(); camera.updateMatrixWorld();
  const context = {object, material, scene, camera, renderId: 1, frameId: 1, time: .2, deltaTime: .01};
  return {owner, renderer, frame, material, object, scene, camera, tint, shift, context,
    compile: () => owner.compile(material, object, context)};
}
const floats = packets => packets.flatMap(bytes => Array.from(new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4)));

test('an empty lighting context still observes new hooks, children and the 64-node limit', () => {
  const root = N.context();
  const inspect = () => inspectThreeLightingContext(THREE, root);
  const cache = () => inspectThreeLightingContext(THREE, root, 'GRAPH', false);
  const initial = cache();
  assert.equal(initial, JSON.stringify(['lighting-context', [[root.id, root.version, []]]]));
  assert.deepEqual(inspectThreeLightingContext(THREE, root, 'GRAPH', 'both'), {signature: null, cache: initial});
  assert.equal(inspect(), null);
  root.needsUpdate = true;
  assert.notEqual(cache(), initial);
  root.value.getAO = () => N.float(.25);
  assert.notEqual(inspect(), null);
  root.node = N.context();
  root.node.value = root.value;
  root.value = {};
  assert.notEqual(inspect(), null);
  root.node.value = {};
  assert.equal(inspect(), null);
  root.extra = N.float(.5);
  assert.throws(inspect, {code: 'THREE_NODE_PROGRAM_GRAPH'});
  root.extra = null;
  let last = root.node;
  for (let i = 2; i < 64; i++) {
    last.node = N.context();
    last = last.node;
  }
  assert.equal(inspect(), null);
  last.node = N.context();
  assert.throws(inspect, {code: 'THREE_NODE_PROGRAM_GRAPH'});
});

test('one lighting context inspection preserves both shader and RenderObject keys', t => {
  const child = N.context({getAO: () => N.float(.5)});
  const highp = N.context(child, {modelViewMatrix: N.highpModelViewMatrix, forceUVContext: false});
  const ownKeys = Reflect.ownKeys;
  let visits = 0;
  t.mock.method(Reflect, 'ownKeys', node => {
    if (node === child || node === highp) visits++;
    return ownKeys(node);
  });
  for (const context of [null, N.context(), child, highp]) {
    const signature = inspectThreeLightingContext(THREE, context);
    const cache = inspectThreeLightingContext(THREE, context, 'GRAPH', false);
    visits = 0;
    assert.deepEqual(inspectThreeLightingContext(THREE, context, 'GRAPH', 'both'), {signature, cache});
    if (context === highp) {
      assert.notEqual(signature, cache);
      assert.equal(visits, 2);
    }
  }
  Object.defineProperty(child, Symbol('extra'), {get() { assert.fail('unexpected context getter'); }});
  assert.throws(() => inspectThreeLightingContext(THREE, highp, 'GRAPH', 'both'), {code: 'THREE_NODE_PROGRAM_GRAPH'});
});

for (const Material of [THREE.MeshStandardMaterial, THREE.MeshPhysicalMaterial])
test(`${Material.name} retains ordinary scene draws, with live uniforms and source invalidation`, t => {
  const {owner, renderer, object, context} = rig(t);
  const material = object.material = new Material({roughness: .4375});
  const lights = [new THREE.DirectionalLight()];
  if (Material === THREE.MeshPhysicalMaterial)
    context.camera = new THREE.ArrayCamera([context.camera, context.camera.clone()]);
  Object.assign(context, {material, lights, sourceLightsNode: N.lights(lights), scenePMREM: null});
  function draw() {
    context.frameId = context.renderId = ++renderer.info.calls;
    const descriptor = owner.compile(material, object, context);
    const retained = owner.retainedHit;
    const packet = owner.captureDraw(descriptor, {...context, retained});
    return {descriptor, retained, values: floats(packet.uniforms)};
  }
  const first = draw();
  assert.ok(first.values.includes(.4375));
  assert.equal(first.retained, false);
  assert.equal(owner.retained(material, object, context), true);
  material.roughness = .8125;
  const second = draw();
  assert.equal(second.retained, true);
  assert.equal(second.descriptor, first.descriptor);
  assert.ok(second.values.includes(.8125));
  material.needsUpdate = true;
  assert.equal(draw().retained, false);
  assert.equal(draw().retained, true);
  if (context.camera.isArrayCamera) {
    context.camera.cameras.push(context.camera.cameras[0].clone());
    const expanded = draw();
    assert.equal(expanded.retained, false);
    assert.notEqual(expanded.descriptor, first.descriptor);
    assert.equal(draw().retained, true);
  }
  lights.push(new THREE.AmbientLight());
  context.sourceLightsNode.setLights(lights);
  const lit = draw();
  assert.equal(lit.retained, false);
  assert.notEqual(lit.descriptor.fragment, first.descriptor.fragment);
  assert.equal(draw().retained, true);
  object.receiveShadow = true;
  assert.equal(draw().retained, false);
  material.dispose();
  assert.equal(owner.retained(material, object, context), false);
  assert.equal(draw().retained, false);
  let keys = 0;
  material.customProgramCacheKey = () => 'authored-' + ++keys;
  material.needsUpdate = true;
  assert.equal(owner.retained(material, object, context), false);
  assert.equal(draw().retained, false);
  assert.equal(keys, 2, 'source comparison and replacement both run');
});

test('a retained physical draw checks the light graph without copying the material again', t => {
  const {owner, renderer, object, context} = rig(t);
  let scans = 0;
  const material = object.material = new Proxy(new THREE.MeshPhysicalMaterial(), {
    ownKeys(source) { scans++; return Reflect.ownKeys(source); },
  });
  const lights = [new THREE.DirectionalLight()];
  Object.assign(context, {material, lights, sourceLightsNode: N.lights(lights), scenePMREM: null});
  function draw() {
    context.frameId = context.renderId = ++renderer.info.calls;
    const descriptor = owner.compile(material, object, context);
    return owner.captureDraw(descriptor, {...context, retained: owner.retainedHit});
  }
  draw(); scans = 0;
  material.roughness = .375;
  assert.ok(floats(draw().uniforms).includes(.375));
  assert.equal(owner.retainedHit, true);
  assert.equal(scans, 1, 'only the live material key is scanned');
  material.lightsNode = N.vec3(1);
  assert.throws(draw, {code: 'THREE_NODE_PROGRAM_GRAPH'});
});

for (const Material of [THREE.SpriteMaterial, THREE.SpriteNodeMaterial])
for (const perspective of [false, true]) test(`${Material.name} retains authored sprite WGSL and live billboard uniforms with perspective=${perspective}`, t => {
  const f = rig(t), material = new Material(), object = new THREE.Sprite(material);
  const camera = perspective ? f.camera : new THREE.OrthographicCamera(-2, 2, 2, -2, .1, 100);
  camera.position.z = 4; camera.coordinateSystem = THREE.WebGPUCoordinateSystem;
  camera.updateProjectionMatrix(); camera.updateMatrixWorld();
  object.center.set(.125, .875); object.scale.set(-2, 3, 1); object.updateMatrixWorld();
  object.modelViewMatrix.multiplyMatrices(camera.matrixWorldInverse, object.matrixWorld);
  const rotation = N.uniform(.375).setName('spriteRotation'), scale = N.uniform(new THREE.Vector2(.625, .8125)).setName('spriteScale');
  material.colorNode = N.vec3(.25, .5, .75); material.opacityNode = N.shapeCircle();
  material.rotationNode = rotation; material.scaleNode = scale; material.sizeAttenuation = false;
  const context = {...f.context, object, material, camera};
  const descriptor = f.owner.compile(material, object, context), source = new THREE.WGSLNodeBuilder(object, f.renderer);
  source.scene = f.scene; source.camera = camera; source.build();
  assert.equal(descriptor.vertex, source.vertexShader); assert.equal(descriptor.fragment, source.fragmentShader);
  assert.match(descriptor.vertex, /spriteRotation/); assert.match(descriptor.vertex, /spriteScale/);
  const first = f.owner.capture(descriptor, context), saved = first.map(bytes => bytes.slice());
  assert.ok(floats(first).includes(.375)); assert.ok(floats(first).includes(.625)); assert.ok(floats(first).includes(.8125));
  rotation.value = .6875; scale.value.set(.9375, .4375); object.center.set(.3125, .5625);
  assert.equal(f.owner.compile(material, object, context), descriptor, 'live sprite inputs retain their source program');
  const second = f.owner.capture(descriptor, {...context, renderId: 2});
  for (const value of [.6875, .9375, .4375, .3125, .5625]) assert.ok(floats(second).includes(value));
  assert.deepEqual(first, saved, 'accepted billboard uniforms are immutable');
  material.scaleNode = scale.mul(2);
  const replacement = f.owner.compile(material, object, context);
  assert.notEqual(replacement, descriptor); assert.notEqual(replacement.vertex, descriptor.vertex);
});

test('sprite graph admission traverses scale and rotation before authored updates', t => {
  const f = rig(t), material = new THREE.SpriteNodeMaterial(), object = new THREE.Sprite(material);
  let updates = 0;
  material.colorNode = N.uniform(.5).onObjectUpdate(() => { updates++; return .5; });
  const storage = N.storage(new THREE.StorageBufferAttribute(1, 4), 'vec4', 1);
  for (const slot of ['scaleNode', 'rotationNode']) {
    material[slot] = N.Fn(() => { storage.element(0).assign(N.vec4(1)); return N.float(1); })();
    assert.throws(() => f.owner.compile(material, object, {...f.context, object, material}), {code: 'THREE_NODE_PROGRAM_STORAGE'});
    material[slot] = null;
  }
  assert.equal(updates, 0); assert.equal(f.owner.diagnostics.programs, 0);
});

test('sprite program keys do not observe unrelated mesh center accessors', t => {
  const f = rig(t);
  Object.defineProperty(f.object, 'center', {get() { throw new Error('Unused mesh center was observed'); }});
  const descriptor = f.compile();
  assert.equal(f.compile(), descriptor);
  assert.ok(f.owner.capture(descriptor, f.context).length > 0);
});

for (const Class of [THREE.MeshLambertNodeMaterial, THREE.MeshPhongNodeMaterial,
  THREE.MeshStandardNodeMaterial, THREE.MeshPhysicalNodeMaterial, THREE.MeshStandardMaterial]) {
  for (const transparent of [false, true]) test(`${Class.name} retains source GI/AO context composition with transparent=${transparent}`, t => {
    const f = rig(t), material = new Class({transparent}); f.object.material = material;
    const ao = N.uniform(.375).setName('contextOcclusion'), gi = N.uniform(new THREE.Vector3(.25, .5, .75)).setName('contextIrradiance');
    f.renderer.contextNode = N.builtinGIContext(ao, gi);
    if (material.isNodeMaterial) material.aoNode = N.uniform(.625).setName('materialOcclusion');
    const context = {...f.context, material};
    const descriptor = f.owner.compile(material, f.object, context);
    const source = new THREE.WGSLNodeBuilder(f.object, f.renderer);
    source.scene = f.scene; source.camera = f.camera; source.lightsNode = N.lights([]); source.build();
    const canonical = shader => shader.replace(/NodeBuffer_\d+/g, 'NodeBuffer');
    assert.equal(canonical(descriptor.vertex), canonical(source.vertexShader));
    assert.equal(canonical(descriptor.fragment), canonical(source.fragmentShader));
    assert.equal(descriptor.fragment.includes('contextIrradiance'), !transparent);
    assert.equal(descriptor.fragment.includes('contextOcclusion'), !transparent);
    const first = f.owner.capture(descriptor, context), saved = first.map(bytes => bytes.slice());
    ao.value = .875; gi.value.set(.125, .625, .875);
    assert.equal(f.owner.compile(material, f.object, context), descriptor, 'live context inputs retain the shader');
    const second = f.owner.capture(descriptor, {...context, renderId: 2});
    assert.deepEqual(first, saved, 'accepted context uniforms remain immutable');
    if (!transparent) {
      assert.ok(floats(first).includes(.375)); assert.ok(floats(second).includes(.875));
    }
  });
}

test('lighting context admission never evaluates hooks and rejects structural changes before updates', t => {
  const f = rig(t); let builds = 0, updates = 0;
  const material = new THREE.MeshStandardNodeMaterial(); f.object.material = material;
  const ao = N.uniform(.5).onObjectUpdate(() => { updates++; return .5; });
  const hook = () => { builds++; return ao; };
  f.renderer.contextNode = N.context({getAO: hook});
  const context = {...f.context, material};
  f.owner.inspect(material, f.object, context); assert.equal(builds, 0);
  let descriptor = f.owner.compile(material, f.object, context);
  assert.ok(builds > 0); const built = builds;
  f.owner.capture(descriptor, context); assert.equal(builds, built); assert.equal(updates, 1);
  for (const change of [
    () => { f.renderer.contextNode.value.getAO = () => ao.mul(.5); },
    () => { f.renderer.contextNode.needsUpdate = true; },
    () => { f.renderer.contextNode = N.builtinAOContext(ao); },
  ]) {
    change(); const previousUpdates = updates;
    assert.throws(() => f.owner.capture(descriptor, {...context, renderId: 2}), {code: 'THREE_NODE_PROGRAM_CHANGED'});
    assert.equal(updates, previousUpdates);
    const next = f.owner.compile(material, f.object, context); assert.notEqual(next, descriptor); descriptor = next;
  }
});

test('lighting contexts retain nested source precedence and reject arbitrary context traversal', t => {
  const f = rig(t), ao = N.uniform(.5);
  const nested = N.builtinAOContext(ao, N.builtinGIContext(ao, N.vec3(.25)));
  assert.notEqual(inspectThreeLightingContext(THREE, nested), null);
  assert.equal(inspectThreeLightingContext(THREE, N.context()), null);
  assert.equal(inspectThreeLightingContext(THREE, N.context(N.context())), null);
  for (const context of [N.context({getOutput: 1}), N.context({getShadow: 1}), N.context({getAO: ao}),
    N.builtinAOContext(ao, N.float(1)), N.context(Object.defineProperty({}, 'getAO', {get() { assert.fail('accessor evaluated'); }}))])
    assert.throws(() => inspectThreeLightingContext(THREE, context), {code: 'THREE_NODE_PROGRAM_GRAPH'});
  const cycle = N.context(); cycle.node = cycle;
  assert.throws(() => inspectThreeLightingContext(THREE, cycle), {code: 'THREE_NODE_PROGRAM_GRAPH'});
  f.renderer.contextNode = N.context(); const descriptor = f.compile();
  f.renderer.contextNode = N.context(); assert.equal(f.compile(), descriptor, 'neutral source contexts share the graph');
});

test('material lighting context overrides the source renderer hook without replacing either context', t => {
  const f = rig(t), material = new THREE.MeshStandardNodeMaterial(); f.object.material = material;
  const rendererContext = N.builtinAOContext(N.uniform(.25).setName('rendererAO'));
  const materialContext = N.builtinAOContext(N.uniform(.75).setName('materialAOOverride'));
  f.renderer.contextNode = rendererContext; material.contextNode = materialContext;
  const descriptor = f.owner.compile(material, f.object, {...f.context, material});
  assert.match(descriptor.fragment, /materialAOOverride/); assert.doesNotMatch(descriptor.fragment, /rendererAO/);
  assert.equal(f.renderer.contextNode, rendererContext); assert.equal(material.contextNode, materialContext);
});

for (const Class of [THREE.MeshBasicMaterial, THREE.MeshBasicNodeMaterial]) test(`${Class.name} retains source AO context modulation`, t => {
  const f = rig(t), material = new Class(); f.object.material = material;
  f.renderer.contextNode = N.builtinAOContext(N.uniform(.375).setName('basicContextAO'));
  const descriptor = f.owner.compile(material, f.object, {...f.context, material});
  const source = new THREE.WGSLNodeBuilder(f.object, f.renderer);
  source.scene = f.scene; source.camera = f.camera; source.lightsNode = N.lights([]); source.build();
  assert.equal(descriptor.fragment, source.fragmentShader);
  assert.match(descriptor.fragment, /basicContextAO/);
  assert.ok(floats(f.owner.capture(descriptor, {...f.context, material})).includes(.375));
});

function clippingPlanes(descriptor, packets, count) {
  const match = new RegExp(`struct (NodeBuffer_\\d+)Struct \\{\\s*value : array< vec4<f32>, ${count} >`).exec(descriptor.fragment);
  assert.ok(match, 'the retained source clipping uniform array exists');
  return uniformValues(packets, uniformMember(descriptor, match[1]));
}
for (const samples of [1, 4]) test(`native clipping retains source union/intersection WGSL and ${samples}x coverage`, t => {
  const f = rig(t); f.renderer.currentSamples = samples; f.material.alphaToCoverage = true;
  f.context.clippingContext = {unionPlanes: [new THREE.Vector4(1, 0, 0, .25), new THREE.Vector4(0, 1, 0, .5)],
    intersectionPlanes: [new THREE.Vector4(0, 0, 1, .75)]};
  const d = f.compile(), source = new THREE.WGSLNodeBuilder(f.object, f.renderer);
  source.scene = f.scene; source.camera = f.camera; source.clippingContext = f.context.clippingContext; source.build();
  const canonical = shader => shader.replace(/NodeBuffer_\d+/g, 'NodeBuffer');
  assert.equal(canonical(d.vertex), canonical(source.vertexShader));
  assert.equal(canonical(d.fragment), canonical(source.fragmentShader));
  assert.equal(d.fragment.includes('fwidth'), samples > 1);
  const first = f.owner.capture(d, f.context), saved = first.map(bytes => bytes.slice());
  assert.deepEqual(clippingPlanes(d, first, 2), [1, 0, 0, .25, 0, 1, 0, .5]);
  assert.deepEqual(clippingPlanes(d, first, 1), [0, 0, 1, .75]);
  f.context.clippingContext = {unionPlanes: [new THREE.Vector4(0, 1, 0, 1.25), new THREE.Vector4(1, 0, 0, 1.5)],
    intersectionPlanes: [new THREE.Vector4(0, 0, 1, 1.75)]};
  assert.equal(f.compile(), d, 'live plane values reuse the clipping shader');
  const second = f.owner.capture(d, {...f.context, renderId: 2});
  assert.deepEqual(clippingPlanes(d, second, 2), [0, 1, 0, 1.25, 1, 0, 0, 1.5]);
  assert.deepEqual(clippingPlanes(d, second, 1), [0, 0, 1, 1.75]);
  assert.deepEqual(first, saved, 'accepted draws retain the earlier projected plane bytes');
});
test('clipping layouts and coverage changes require fresh programs before source draw updates', t => {
  const f = rig(t); let updates = 0;
  f.material.colorNode = N.uniform(.5).onObjectUpdate(() => { updates++; return .5; });
  let d = f.compile();
  for (const change of [
    () => { f.context.clippingContext = {unionPlanes: [new THREE.Vector4(1, 0, 0, 0)], intersectionPlanes: []}; },
    () => { f.context.clippingContext.intersectionPlanes.push(f.context.clippingContext.unionPlanes.pop()); },
    () => { f.material.alphaToCoverage = true; },
    () => { f.renderer.currentSamples = 4; },
    () => { f.context.clippingContext = null; },
  ]) {
    change(); const before = updates;
    assert.throws(() => f.owner.capture(d, f.context), {code: 'THREE_NODE_PROGRAM_CHANGED'});
    assert.equal(updates, before);
    const next = f.compile(); assert.notEqual(next, d); d = next;
    f.owner.capture(d, {...f.context, renderId: updates + 1});
  }
});
test('native clipping keeps legacy material and renderer plane contracts separate', t => {
  const f = rig(t), plane = new THREE.Plane(new THREE.Vector3(1, 0, 0), 0);
  f.material.clippingPlanes = [plane]; assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_EFFECT'});
  f.material.clippingPlanes = null; f.renderer.clippingPlanes = [plane];
  assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_EFFECT'});
});
function uniformMember(descriptor, name, stage = 'fragment') {
  const match = new RegExp(`@binding\\(\\s*(\\d+)\\s*\\)\\s*@group\\(\\s*(\\d+)\\s*\\)\\s*var<uniform>\\s+${name}\\s*:`).exec(descriptor[stage]);
  assert.ok(match, `${name} is bound in the ${stage} shader`);
  const group = Number(match[2]), member = descriptor.groups[group].uniforms.find(value => value.binding === Number(match[1]));
  assert.ok(member); return {group, ...member};
}
function uniformValues(packets, member, Type = Float32Array) {
  const bytes = packets[member.group];
  return Array.from(new Type(bytes.buffer, bytes.byteOffset + member.offset, member.byteLength / 4));
}
function dataTexture({linear = true, type = THREE.UnsignedByteType} = {}) {
  const pixels = type === THREE.FloatType ? new Float32Array(16) : type === THREE.HalfFloatType ? new Uint16Array(16) : new Uint8Array(16);
  const texture = new THREE.DataTexture(pixels, 2, 2, THREE.RGBAFormat, type);
  if (linear) texture.minFilter = texture.magFilter = THREE.LinearFilter;
  return texture;
}
function sourceFogBuilder(f) {
  const builder = new THREE.WGSLNodeBuilder(f.object, f.renderer), fog = f.scene.fog;
  builder.material = f.material; builder.context.material = f.material;
  builder.scene = f.scene; builder.camera = f.camera;
  // The retained NodeManager.updateFog graph is the shader oracle. Keep its
  // references and group, with no local fog equation or named replacement.
  if (f.scene.fogNode && f.material.fog === true) builder.fogNode = f.scene.fogNode;
  else if (fog && f.material.fog === true) {
    const color = N.reference('color', 'color', fog).setGroup(N.renderGroup);
    builder.fogNode = fog.isFogExp2
      ? N.fog(color, N.densityFogFactor(N.reference('density', 'float', fog).setGroup(N.renderGroup)))
      : N.fog(color, N.rangeFogFactor(N.reference('near', 'float', fog).setGroup(N.renderGroup),
        N.reference('far', 'float', fog).setGroup(N.renderGroup)));
  }
  builder.build(); return builder;
}
function fogValues(d, packets, exponential) {
  // The pinned render block starts with the projection and view matrices;
  // NodeManager's color and range/density references follow those 32 words.
  return uniformValues(packets, uniformMember(d, 'render')).slice(32, exponential ? 36 : 37);
}
for (const Fog of [THREE.Fog, THREE.FogExp2]) {
  test(`${Fog.name} retains the exact source shader and live render-group fields`, t => {
    const f = rig(t), exponential = Fog === THREE.FogExp2;
    f.scene.fog = exponential ? new Fog(new THREE.Color(.125, .25, .5), .125)
      : new Fog(new THREE.Color(.125, .25, .5), 1.5, 8.5);
    const d = f.compile(), source = sourceFogBuilder(f);
    assert.equal(d.vertex, source.vertexShader); assert.equal(d.fragment, source.fragmentShader);
    const first = f.owner.capture(d, f.context), saved = first.map(bytes => bytes.slice());
    assert.deepEqual(fogValues(d, first, exponential), exponential ? [.125, .25, .5, .125] : [.125, .25, .5, 1.5, 8.5]);
    f.scene.fog.color = new THREE.Color(.75, .625, .875);
    if (exponential) f.scene.fog.density = .375;
    else { f.scene.fog.near = 2.5; f.scene.fog.far = 10.5; }
    assert.equal(f.compile(), d, 'color replacement and scalar edits retain the compiled source graph');
    const second = f.owner.capture(d, {...f.context, renderId: 2});
    assert.deepEqual(fogValues(d, second, exponential), exponential ? [.75, .625, .875, .375] : [.75, .625, .875, 2.5, 10.5]);
    assert.deepEqual(first, saved, 'accepted draws own their earlier fog bytes');
  });
}
test('native fog honors the source render-group version across repeated captures', t => {
  const f = rig(t); f.scene.fog = new THREE.Fog(new THREE.Color(.125, .25, .5), 1.5, 8.5);
  const d = f.compile(), first = f.owner.capture(d, f.context);
  f.scene.fog.color.setRGB(.75, .625, .875); f.scene.fog.near = 2.5; f.scene.fog.far = 10.5;
  const sameRender = f.owner.capture(d, f.context);
  assert.deepEqual(fogValues(d, sameRender, false), fogValues(d, first, false));
  const nextRender = f.owner.capture(d, {...f.context, renderId: 2});
  assert.deepEqual(fogValues(d, nextRender, false), [.75, .625, .875, 2.5, 10.5]);
  assert.deepEqual(fogValues(d, first, false), [.125, .25, .5, 1.5, 8.5]);
});
test('native fog identity, kind, presence and material enable changes rebuild before draw updates', t => {
  const f = rig(t); let updates = 0;
  f.material.colorNode = N.uniform(new THREE.Color()).onObjectUpdate(() => { updates++; });
  let d = f.compile();
  for (const change of [
    () => { f.scene.fog = new THREE.Fog(new THREE.Color(.125, .25, .5), 1, 8); },
    () => { f.scene.fog = f.scene.fog.clone(); },
    () => { f.scene.fog = new THREE.FogExp2(new THREE.Color(.125, .25, .5), .25); },
    () => { f.material.fog = false; },
    () => { f.material.fog = true; },
    () => { f.scene.fog = null; },
  ]) {
    change(); const previousUpdates = updates;
    assert.throws(() => f.owner.capture(d, f.context), {code: 'THREE_NODE_PROGRAM_CHANGED'});
    assert.equal(updates, previousUpdates, 'stale fog contexts reject before application updates');
    const next = f.compile(); assert.notEqual(next, d); d = next;
    const source = sourceFogBuilder(f);
    assert.equal(d.fragment, source.fragmentShader);
    f.owner.capture(d, {...f.context, renderId: updates + 1});
  }
});
test('material fog:false excludes ordinary and authored scene fog from its native graph', t => {
  const f = rig(t); f.material.fog = false; const d = f.compile();
  f.scene.fog = new THREE.Fog(new THREE.Color(.125, .25, .5), 1, 8);
  assert.equal(f.compile(), d); assert.equal(d.fragment, sourceFogBuilder(f).fragmentShader);
  f.scene.fogNode = N.vec4(.5);
  assert.equal(f.compile(), d); f.owner.capture(d, f.context);
  f.material.fog = true;
  const enabled = f.compile();
  assert.notEqual(enabled, d); assert.equal(enabled.fragment, sourceFogBuilder(f).fragmentShader);
});
test('native fog identity changes made by a source update cannot submit a stale graph', t => {
  const f = rig(t); f.scene.fog = new THREE.Fog(0, 1, 8);
  f.material.colorNode = N.uniform(new THREE.Color()).onObjectUpdate(() => { f.scene.fog = new THREE.FogExp2(0, .25); });
  const d = f.compile();
  assert.throws(() => f.owner.capture(d, f.context), {code: 'THREE_NODE_PROGRAM_CHANGED'});
});
test('authored height fog retains exact source WGSL and overrides ordinary scene fog', t => {
  const f = rig(t), density = N.uniform(.0625), height = N.uniform(2.5);
  f.scene.fog = new THREE.Fog(new THREE.Color(.875, .9375, .8125), 3, 9);
  f.scene.fogNode = N.fog(N.color(.125, .25, .5), N.exponentialHeightFogFactor(density, height));
  const descriptor = f.compile(), source = sourceFogBuilder(f);
  assert.equal(descriptor.vertex, source.vertexShader); assert.equal(descriptor.fragment, source.fragmentShader);
  const first = f.owner.capture(descriptor, f.context), saved = first.map(bytes => bytes.slice());
  assert.ok(floats(first).includes(.0625)); assert.ok(floats(first).includes(2.5));
  assert.ok(!floats(first).includes(.875));
  f.scene.fog = new THREE.FogExp2(0xffffff, .9); density.value = .1875; height.value = 4.5;
  assert.equal(f.compile(), descriptor, 'unused ordinary fog does not replace the authored graph');
  const second = f.owner.capture(descriptor, {...f.context, renderId: 2});
  assert.ok(floats(second).includes(.1875)); assert.ok(floats(second).includes(4.5));
  assert.deepEqual(first, saved);
});
test('shared authored fog keeps source frame/render/object update frequencies and draw context', t => {
  const f = rig(t), calls = {frame: 0, render: 0, object: 0}, contexts = [];
  const perFrame = N.uniform(.125).onFrameUpdate(context => { calls.frame++; contexts.push(context.scene); return .125; });
  const perRender = N.uniform(.25).onRenderUpdate(context => { calls.render++; contexts.push(context.scene); return context.scene.userData.fog; });
  const perObject = N.uniform(.5).onObjectUpdate(context => { calls.object++; contexts.push(context.scene); return context.object.userData.fog; });
  f.scene.userData.fog = .3125; f.object.userData.fog = .4375;
  f.scene.fogNode = N.fog(N.vec3(perFrame, perRender, perObject), N.float(.5));
  const other = new THREE.Mesh(f.object.geometry, f.material); other.userData.fog = .9375; f.scene.add(other);
  f.scene.updateMatrixWorld();
  const a = f.compile(), context = {...f.context, object: other}, b = f.owner.compile(f.material, other, context);
  assert.deepEqual(calls, {frame: 0, render: 0, object: 0});
  const first = f.owner.capture(a, f.context), saved = first.map(bytes => bytes.slice()), second = f.owner.capture(b, context);
  assert.deepEqual(calls, {frame: 1, render: 1, object: 2});
  assert.ok(floats(first).includes(.4375)); assert.ok(floats(second).includes(.9375));
  f.scene.userData.fog = .6875;
  const third = f.owner.capture(a, {...f.context, renderId: 2}); assert.ok(floats(third).includes(.6875));
  assert.deepEqual(calls, {frame: 1, render: 2, object: 3});
  f.owner.capture(b, {...context, renderId: 3, frameId: 2});
  assert.deepEqual(calls, {frame: 2, render: 3, object: 4});
  assert.ok(contexts.every(scene => scene === f.scene)); assert.deepEqual(first, saved);
});
test('authored fog replacement, structural changes and removal rebuild before updates', t => {
  const f = rig(t); let updates = 0;
  f.material.colorNode = N.uniform(new THREE.Color()).onObjectUpdate(() => { updates++; return new THREE.Color(.25, .5, .75); });
  f.scene.fog = new THREE.Fog(0x88aabb, 1, 8);
  f.scene.fogNode = N.vec4(.125, .25, .5, 1);
  let descriptor = f.compile();
  f.owner.capture(descriptor, f.context);
  for (const change of [
    () => { f.scene.fogNode = N.vec4(N.float(.5), N.float(.25), N.float(.125), N.float(1)); },
    () => { f.scene.fogNode.node.nodes[0] = N.float(.75); f.scene.fogNode.needsUpdate = true; },
    () => { f.scene.fogNode = null; },
  ]) {
    change(); const previous = updates;
    assert.throws(() => f.owner.capture(descriptor, f.context), {code: 'THREE_NODE_PROGRAM_CHANGED'});
    assert.equal(updates, previous);
    const next = f.compile(); assert.notEqual(next, descriptor); descriptor = next;
    assert.equal(descriptor.fragment, sourceFogBuilder(f).fragmentShader);
    f.owner.capture(descriptor, {...f.context, renderId: updates + 1});
  }
  assert.deepEqual(fogValues(descriptor, f.owner.capture(descriptor, {...f.context, renderId: 5}), false).slice(-2), [1, 8]);
});
test('fog texture inputs retain native bindings and current per-draw texture identity', t => {
  const f = rig(t), firstTexture = dataTexture(), input = N.texture(firstTexture);
  firstTexture.needsUpdate = true;
  f.scene.fogNode = N.fog(input.rgb, N.float(.375));
  const descriptor = f.compile(); assert.equal(descriptor.fragment, sourceFogBuilder(f).fragmentShader);
  const first = f.owner.captureDraw(descriptor, f.context);
  assert.ok(first.textures.some(binding => binding.texture === firstTexture));
  const secondTexture = dataTexture(); secondTexture.needsUpdate = true; input.value = secondTexture;
  assert.equal(f.compile(), descriptor);
  const second = f.owner.captureDraw(descriptor, {...f.context, renderId: 2});
  assert.ok(second.textures.some(binding => binding.texture === secondTexture));
  assert.ok(!second.textures.some(binding => binding.texture === firstTexture));
  assert.ok(first.textures.some(binding => binding.texture === firstTexture));
});
test('inactive fog graphs remain inert and active graphs undergo the complete native admission checks', t => {
  const f = rig(t);
  f.scene.fogNode = N.storage(new THREE.StorageBufferAttribute(4, 1, Uint32Array), 'uint', 4).toAtomic().element(0).toFloat();
  f.material.fog = false; assert.doesNotThrow(f.compile);
  f.material.fog = true; assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_STORAGE'});
  f.scene.fogNode = N.vec4(.5);
  f.material.colorNode = N.uniform(new THREE.Color()).onObjectUpdate(() => { f.scene.fogNode = N.vec4(.25); });
  const descriptor = f.compile();
  assert.throws(() => f.owner.captureDraw(descriptor, f.context), {code: 'THREE_NODE_PROGRAM_CHANGED'});
});
function pbrRig(t, Material = THREE.MeshStandardNodeMaterial, parameters = {}) {
  const f = rig(t), material = new Material(parameters);
  material.colorNode = f.tint; f.object.material = material;
  const lights = [new THREE.AmbientLight(0xffffff, .125), new THREE.DirectionalLight(0xffffff, 2),
    new THREE.HemisphereLight(0x7799cc, 0x333333, .25), new THREE.PointLight(0xffddaa, 3),
    new THREE.SpotLight(0xaaddff, 4)];
  for (const light of lights) { light.position.set(1, 2, 3); f.scene.add(light); if (light.target) f.scene.add(light.target); }
  f.scene.updateMatrixWorld();
  const context = {...f.context, material, lights};
  return {...f, material, lights, context, compile: () => f.owner.compile(material, f.object, context)};
}
function instanceRig(t, Material = THREE.MeshBasicNodeMaterial, colorStride = 4) {
  const f = rig(t), material = new Material();
  material.colorNode = f.tint; material.positionNode = N.positionLocal.add(N.vec3(f.shift, 0, 0));
  const object = new THREE.InstancedMesh(f.object.geometry, material, 4);
  object.instanceMatrix = new THREE.StorageInstancedBufferAttribute(object.instanceMatrix.array, 16);
  object.instanceColor = new THREE.StorageInstancedBufferAttribute(3, colorStride); object.count = 3;
  f.scene.remove(f.object); f.scene.add(object); f.scene.updateMatrixWorld();
  const context = {...f.context, object, material, lights: []};
  return {...f, material, object, context, compile: () => f.owner.compile(material, object, context)};
}
function cpuInstanceRig(t, {Material = THREE.MeshBasicNodeMaterial, count = 4, colors = 3, uniformLimit = 65536} = {}) {
  const f = rig(t), material = new Material();
  material.colorNode = f.tint; material.positionNode = N.positionLocal.add(N.vec3(f.shift, 0, 0));
  const object = new THREE.InstancedMesh(f.object.geometry, material, count);
  if (colors) object.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(colors * 3).fill(.5), 3);
  object.count = Math.min(count, colors || count); f.renderer._device = {limits: {maxUniformBufferBindingSize: uniformLimit}};
  f.scene.remove(f.object); f.scene.add(object); f.scene.updateMatrixWorld();
  const context = {...f.context, object, material, lights: []};
  return {...f, material, object, context, compile: () => f.owner.compile(material, object, context)};
}
function skinnedRig(t, {Material = THREE.MeshBasicNodeMaterial, count = 2} = {}) {
  const f = rig(t), material = new Material(), geometry = f.object.geometry;
  material.colorNode = f.tint; material.positionNode = N.positionLocal.add(N.vec3(f.shift, 0, 0));
  geometry.setAttribute('skinIndex', new THREE.Uint16BufferAttribute([0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0], 4));
  geometry.setAttribute('skinWeight', new THREE.Float32BufferAttribute([.25, .75, 0, 0, .25, .75, 0, 0, .25, .75, 0, 0, .25, .75, 0, 0], 4));
  geometry.computeTangents();
  const object = new THREE.SkinnedMesh(geometry, material), bones = Array.from({length: count}, () => new THREE.Bone());
  bones[0].add(...bones.slice(1)); object.add(bones[0]); object.bind(new THREE.Skeleton(bones));
  f.scene.remove(f.object); f.scene.add(object); f.scene.updateMatrixWorld();
  const context = {...f.context, object, material, lights: []};
  return {...f, material, object, bones, context, compile: () => f.owner.compile(material, object, context)};
}
function paletteMember(descriptor) {
  const name = /var<uniform>\s+(NodeBuffer_\d+)\s*:/.exec(descriptor.vertex)?.[1];
  assert.ok(name, 'the source skinning palette retains its raw matrix buffer');
  return uniformMember(descriptor, name, 'vertex');
}
for (const Material of [THREE.MeshBasicNodeMaterial, THREE.MeshStandardNodeMaterial]) {
  test(`${Material.name} skins source Uint16 joints and captures the live matrix palette`, t => {
    const f = skinnedRig(t, {Material});
    if (Material === THREE.MeshStandardNodeMaterial) f.material.normalMap = dataTexture();
    const d = f.compile(), palette = paletteMember(d);
    assert.equal(d.attributes.find(a => a.name === 'skinIndex').scalar, 'uint');
    assert.equal(f.object.geometry.attributes.skinIndex.gpuType, THREE.FloatType, 'native admission never rewrites source gpuType');
    assert.match(d.vertex, /skinIndex\s*:\s*vec4<u32>/);
    assert.match(d.vertex, /array< mat4x4<f32>, 2 >/);
    assert.ok(d.vertex.indexOf('skinWeight.x') < d.vertex.indexOf('object.testShift'), 'skinning precedes the authored position node');
    if (Material === THREE.MeshStandardNodeMaterial) {
      assert.match(d.vertex, /normalLocal = .*mat3x3/); assert.match(d.vertex, /tangentLocal/);
    }
    f.bones[1].position.y = .375; f.scene.updateMatrixWorld();
    const first = f.owner.capture(d, f.context), saved = first.map(bytes => bytes.slice());
    assert.deepEqual(uniformValues(first, palette), [...f.object.skeleton.boneMatrices]);
    f.bones[1].position.y = .875; f.scene.updateMatrixWorld();
    const second = f.owner.capture(d, {...f.context, frameId: 2, renderId: 2});
    assert.equal(f.compile(), d); assert.notDeepEqual(second, first); assert.deepEqual(first, saved);
    assert.equal(uniformValues(second, palette)[29], .875);
  });
}
test('source skinning updates a shared skeleton once per frame across separately captured meshes', t => {
  const f = skinnedRig(t), skeleton = f.object.skeleton, update = skeleton.update;
  let updates = 0; skeleton.update = function () { updates++; return update.call(this); };
  const other = new THREE.SkinnedMesh(f.object.geometry, f.material); other.bind(skeleton, f.object.bindMatrix);
  f.scene.add(other); f.scene.updateMatrixWorld();
  const first = f.compile(), second = f.owner.compile(f.material, other, {...f.context, object: other});
  const a = f.owner.capture(first, f.context);
  f.bones[1].position.x = .5; f.scene.updateMatrixWorld();
  const b = f.owner.capture(second, {...f.context, object: other, renderId: 2});
  assert.equal(updates, 1);
  assert.deepEqual(uniformValues(a, paletteMember(first)), uniformValues(b, paletteMember(second)));
  f.owner.capture(second, {...f.context, object: other, frameId: 2, renderId: 3});
  assert.equal(updates, 2); assert.equal(skeleton.boneMatrices[28], .5);
});
test('compatible skeleton replacements stay live while palette layout changes rebuild and reject stale captures', t => {
  const f = skinnedRig(t), d = f.compile(), first = f.owner.capture(d, f.context), saved = first.map(bytes => bytes.slice());
  const previous = f.object.skeleton;
  f.object.skeleton = new THREE.Skeleton(f.bones, previous.boneInverses.map(m => m.clone()));
  f.bones[1].position.x = .625; f.scene.updateMatrixWorld();
  assert.equal(f.compile(), d);
  const second = f.owner.capture(d, {...f.context, frameId: 2, renderId: 2});
  assert.equal(uniformValues(second, paletteMember(d))[28], .625);
  const bone = new THREE.Bone(); f.object.add(bone); f.scene.updateMatrixWorld();
  f.object.skeleton = new THREE.Skeleton([...f.bones, bone], [...previous.boneInverses, new THREE.Matrix4()]);
  assert.throws(() => f.owner.capture(d, {...f.context, frameId: 3, renderId: 3}), {code: 'THREE_NODE_PROGRAM_CHANGED'});
  const next = f.compile(); assert.notEqual(next, d); assert.match(next.vertex, /array< mat4x4<f32>, 3 >/);
  f.owner.capture(next, {...f.context, frameId: 3, renderId: 3}); assert.deepEqual(first, saved);
});
test('source skinning falls back to an unfiltered bone texture above the device uniform palette limit', t => {
  const f = skinnedRig(t, {count: 1025}), d = f.compile(), skeleton = f.object.skeleton;
  assert.ok(skeleton.boneTexture instanceof THREE.DataTexture);
  assert.match(d.vertex, /textureLoad/); assert.doesNotMatch(d.vertex, /array< mat4x4<f32>, 1025 >/);
  assert.ok(d.groups.some(group => group.entries.some(entry => entry.texture?.sampleType === 'unfilterable-float')));
  const texture = skeleton.boneTexture, version = texture.version;
  f.bones.at(-1).position.z = .375; f.scene.updateMatrixWorld();
  const captured = f.owner.captureDraw(d, f.context);
  assert.ok(captured.textures.some(binding => binding.texture === texture));
  assert.equal(texture.version, version + 1); assert.equal(skeleton.boneMatrices[1024 * 16 + 14], .375);
});
test('malformed native skeleton palettes refuse before source draw updates', t => {
  for (const change of [
    f => { f.object.skeleton = null; },
    f => { f.object.skeleton.boneMatrices = new Float32Array(16); },
    f => { f.object.geometry.deleteAttribute('skinWeight'); },
    f => { f.object.bindMatrix = {}; },
  ]) {
    const f = skinnedRig(t); let updates = 0;
    f.material.colorNode = N.uniform(new THREE.Color()).onObjectUpdate(() => { updates++; }); change(f);
    assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_OBJECT'}); assert.equal(updates, 0);
  }
});
function morphRig(t, {relative = false, skinned = false} = {}) {
  const f = skinned ? skinnedRig(t) : rig(t), geometry = f.object.geometry;
  geometry.morphTargetsRelative = relative;
  geometry.morphAttributes.position = [0, 1].map(target => new THREE.Float32BufferAttribute(
    Array.from(geometry.attributes.position.array, (value, component) =>
      (relative ? 0 : value) + (component % 3 === target ? .25 : 0)), 3));
  geometry.morphAttributes.normal = [0, 1].map(target => new THREE.Float32BufferAttribute(
    Array.from(geometry.attributes.normal.array, (value, component) =>
      (relative ? 0 : value) + (component % 3 === target ? .125 : 0)), 3));
  f.object.updateMorphTargets(); f.object.morphTargetInfluences.splice(0, 2, .25, .5);
  return f;
}
function morphMember(descriptor, count = 2) {
  const expression = new RegExp(`struct (NodeBuffer_\\d+)Struct \\{\\s*value : array< vec4<f32>, ${count} >`);
  const name = expression.exec(descriptor.vertex)?.[1]; assert.ok(name, 'source morph influences use padded vec4 array elements');
  return uniformMember(descriptor, name, 'vertex');
}
test('source morph influences retain independent same-frame captures and live relative mode', t => {
  const f = morphRig(t), d = f.compile(), member = morphMember(d), first = f.owner.capture(d, f.context);
  assert.match(d.vertex, /texture_2d_array<f32>/); assert.match(d.vertex, /textureLoad/);
  assert.deepEqual(uniformValues(first, member), [.25, 0, 0, 0, .5, 0, 0, 0]);
  f.object.morphTargetInfluences[0] = .75;
  const second = f.owner.capture(d, {...f.context, renderId: 2});
  f.object.morphTargetInfluences = [1.25, -.5]; f.object.geometry.morphTargetsRelative = true;
  assert.equal(f.compile(), d, 'weights, compatible array replacement and relative mode stay live source data');
  const third = f.owner.capture(d, {...f.context, renderId: 3}); f.object.morphTargetInfluences.fill(99);
  assert.deepEqual(uniformValues(first, member), [.25, 0, 0, 0, .5, 0, 0, 0]);
  assert.deepEqual(uniformValues(second, member), [.75, 0, 0, 0, .5, 0, 0, 0]);
  assert.deepEqual(uniformValues(third, member), [1.25, 0, 0, 0, -.5, 0, 0, 0]);
});
test('source morph graphs retain packed targets through geometry disposal and version-only material updates', t => {
  const f = morphRig(t), d = f.compile(), first = f.owner.captureDraw(d, f.context);
  const texture = first.textures.find(binding => binding.texture.isDataArrayTexture).texture;
  assert.deepEqual([texture.image.width, texture.image.height, texture.image.depth], [8, 1, 2]);
  assert.deepEqual([...texture.image.data.subarray(0, 8)], [-.25, .5, 0, 0, .125, 0, 1, 0]);
  const oldData = texture.image.data.slice(), target = f.object.geometry.morphAttributes.position[0];
  target.array[0] = 5; target.needsUpdate = true;
  assert.equal(f.compile(), d); f.owner.captureDraw(d, {...f.context, renderId: 2});
  assert.deepEqual(texture.image.data, oldData, 'same-count source attribute edits do not regenerate its cached texture');
  f.object.geometry.dispose();
  assert.equal(f.compile(), d, 'geometry disposal keeps the existing source node graph');
  f.material.needsUpdate = true;
  assert.equal(f.compile(), d, 'version-only updates keep an unchanged source shader key');
  assert.equal(f.compile(), d, 'the new material version is acknowledged without rebuilding next time');
  const retained = f.owner.captureDraw(d, {...f.context, renderId: 3});
  assert.equal(retained.textures.find(binding => binding.texture.isDataArrayTexture).texture, texture);
  assert.deepEqual(texture.image.data, oldData);
  f.material.dispose();
  const next = f.compile(), second = f.owner.captureDraw(next, {...f.context, renderId: 4});
  const replacement = second.textures.find(binding => binding.texture.isDataArrayTexture).texture;
  assert.notEqual(next, d); assert.notEqual(replacement, texture); assert.equal(replacement.image.data[0], 5);
  assert.deepEqual(texture.image.data, oldData); assert.equal(first.textures.find(binding => binding.texture.isDataArrayTexture).texture, texture);
});
test('morph count changes rebuild source textures and influence buffers before accepting another draw', t => {
  const f = morphRig(t), d = f.compile(), first = f.owner.capture(d, f.context), saved = first.map(bytes => bytes.slice());
  f.object.geometry.dispose();
  for (const name of ['position', 'normal']) f.object.geometry.morphAttributes[name].push(f.object.geometry.morphAttributes[name][0].clone());
  f.object.updateMorphTargets();
  f.material.needsUpdate = true;
  assert.throws(() => f.owner.capture(d, {...f.context, renderId: 2}), {code: 'THREE_NODE_PROGRAM_CHANGED'});
  const next = f.compile(); assert.notEqual(next, d); assert.equal(morphMember(next, 3).byteLength, 48);
  assert.equal(f.owner.captureDraw(next, {...f.context, renderId: 2}).textures.find(binding => binding.texture.isDataArrayTexture).texture.image.depth, 3);
  assert.deepEqual(first, saved);
});
test('retained morph graphs rebuild for new geometry and actual material graph changes', t => {
  const f = morphRig(t), first = f.compile(), geometry = f.object.geometry;
  geometry.dispose(); f.material.alphaHash = true; f.material.needsUpdate = true;
  const changed = f.compile(); assert.notEqual(changed, first); assert.match(changed.fragment, /getAlphaHashThreshold/);
  f.object.geometry = geometry.clone();
  f.object.geometry.morphAttributes.position[0].array[0] = 7;
  f.material.needsUpdate = true;
  const replaced = f.compile(); assert.notEqual(replaced, changed);
  const draw = f.owner.captureDraw(replaced, {...f.context, renderId: 2});
  assert.equal(draw.textures.find(binding => binding.texture.isDataArrayTexture).texture.image.data[0], 7);
  assert.equal(f.compile(), replaced);
});
function sourceMorphMaterialKey(f, material) {
  return SourceRenderObject.prototype.getMaterialCacheKey.call({object: f.object, material, geometry: f.object.geometry,
    renderer: f.renderer, context: {id: 1}, clippingContextCacheKey: '0/0',
    getGeometryCacheKey: SourceRenderObject.prototype.getGeometryCacheKey});
}
for (const Material of [THREE.MeshStandardMaterial, THREE.MeshStandardNodeMaterial])
test(`${Material.name} morph invalidation follows source numeric keys at the version boundary`, t => {
  const f = morphRig(t), material = new Material({roughness: 0}); f.object.material = material;
  material.onBeforeCompile = () => { assert.fail('native cache checks must not invoke a legacy compile hook'); };
  const context = {...f.context, material}, compile = () => f.owner.compile(material, f.object, context);
  const texture = descriptor => f.owner.captureDraw(descriptor, context).textures.find(binding => binding.texture.isDataArrayTexture).texture;
  const key = sourceMorphMaterialKey(f, material), first = compile(), original = texture(first), target = f.object.geometry.morphAttributes.position[0];
  target.array[0] = 7; f.object.geometry.dispose(); material.roughness = .5;
  assert.notEqual(sourceMorphMaterialKey(f, material), key);
  assert.equal(compile(), first, 'unversioned source edits update uniforms without replacing the morph graph');
  material.needsUpdate = true;
  const changed = compile(); assert.notEqual(changed, first); assert.equal(texture(changed).image.data[0], 7);
  const nonzeroKey = sourceMorphMaterialKey(f, material);
  target.array[0] = 11; f.object.geometry.dispose(); material.roughness = .75; material.needsUpdate = true;
  assert.equal(sourceMorphMaterialKey(f, material), nonzeroKey);
  assert.equal(compile(), changed, 'nonzero-to-nonzero source properties keep the same graph');
  assert.equal(texture(changed).image.data[0], 7); assert.notEqual(original.image.data[0], 7);
  material.roughness = 0; material.needsUpdate = true;
  assert.notEqual(sourceMorphMaterialKey(f, material), nonzeroKey);
  const zero = compile(); assert.notEqual(zero, changed); assert.equal(texture(zero).image.data[0], 11);
});
test('morph target identity changes wait for source invalidation and preserve the old packed texture', t => {
  const f = morphRig(t), key = sourceMorphMaterialKey(f, f.material), first = f.compile();
  const target = f.object.geometry.morphAttributes.position[0].clone(); target.array[0] = 7;
  f.object.geometry.dispose(); f.object.geometry.morphAttributes.position[0] = target;
  f.object.geometry.morphAttributes.position[Symbol.iterator] = () => { assert.fail('source morph keys use indexed targets'); };
  assert.notEqual(sourceMorphMaterialKey(f, f.material), key); assert.equal(f.compile(), first);
  f.material.needsUpdate = true;
  const changed = f.compile(); assert.notEqual(changed, first);
  assert.equal(f.owner.captureDraw(changed, f.context).textures.find(binding => binding.texture.isDataArrayTexture).texture.image.data[0], 7);
});
test('a context-driven morph reconstruction acknowledges current material construction properties', t => {
  const f = morphRig(t), material = new THREE.MeshStandardNodeMaterial({roughness: 0}); f.object.material = material;
  const context = {...f.context, material}, compile = () => f.owner.compile(material, f.object, context), first = compile();
  material.roughness = .5; f.renderer.contextNode = N.builtinAOContext(N.uniform(.5));
  const changed = compile(); assert.notEqual(changed, first);
  const key = sourceMorphMaterialKey(f, material);
  f.object.geometry.morphAttributes.position[0].array[0] = 7; f.object.geometry.dispose(); material.needsUpdate = true;
  assert.equal(sourceMorphMaterialKey(f, material), key); assert.equal(compile(), changed);
  assert.notEqual(f.owner.captureDraw(changed, context).textures.find(binding => binding.texture.isDataArrayTexture).texture.image.data[0], 7);
});
for (const property of ['alphaTest', 'clearcoat']) test(`morph source ${property} accessors retain zero/nonzero construction semantics`, t => {
  const f = morphRig(t), material = new THREE.MeshPhysicalMaterial({[property]: -1}); f.object.material = material;
  const context = {...f.context, material}, compile = () => f.owner.compile(material, f.object, context);
  const key = sourceMorphMaterialKey(f, material), first = compile();
  f.object.geometry.morphAttributes.position[0].array[0] = 7; f.object.geometry.dispose(); material[property] = 0; material.needsUpdate = true;
  assert.notEqual(sourceMorphMaterialKey(f, material), key);
  const changed = compile(); assert.notEqual(changed, first);
  assert.equal(f.owner.captureDraw(changed, context).textures.find(binding => binding.texture.isDataArrayTexture).texture.image.data[0], 7);
});
test('source morphing precedes skinning and their independently captured uniforms coexist', t => {
  const f = morphRig(t, {relative: true, skinned: true}), d = f.compile();
  assert.ok(d.vertex.indexOf('textureLoad') < d.vertex.indexOf('skinWeight.x'));
  f.bones[1].position.x = .375; f.scene.updateMatrixWorld();
  const draw = f.owner.captureDraw(d, f.context);
  assert.deepEqual(uniformValues(draw.uniforms, morphMember(d)), [.25, 0, 0, 0, .5, 0, 0, 0]);
  assert.ok(d.groups.flatMap(group => group.uniforms).some(member => member.byteLength === 128));
  assert.equal(f.object.skeleton.boneMatrices[28], .375);
});
function instancedMorphRig(t, {relative = true, uniformInfluences = false} = {}) {
  const f = morphRig(t, {relative}), object = new THREE.InstancedMesh(f.object.geometry, f.material, 4);
  for (let index = 0; index < 4; index++) {
    object.setMatrixAt(index, new THREE.Matrix4().makeTranslation(index * .5, 0, 0));
    f.object.morphTargetInfluences = [index * .25 - .25, 1.25 - index * .5];
    object.setMorphAt(index, f.object);
  }
  if (!relative || uniformInfluences) object.morphTargetInfluences = [.25, .5];
  object.morphTexture.needsUpdate = true;
  f.scene.remove(f.object); f.scene.add(object); f.scene.updateMatrixWorld();
  const context = {...f.context, object};
  return {...f, object, context, compile: () => f.owner.compile(f.material, object, context)};
}
for (const relative of [true, false]) test(`native per-instance morphs preserve source texture loads and ${relative ? 'relative' : 'absolute'} base semantics`, t => {
  const f = instancedMorphRig(t, {relative});
  // In r186 the texture branch does not initialize an unused influences UBO.
  // The source-valid absolute case first constructs its single-instance path.
  if (!relative) { f.object.count = 1; f.compile(); f.object.count = 4; }
  const d = f.compile();
  const builder = new THREE.WGSLNodeBuilder(f.object, f.renderer);
  builder.scene = f.scene; builder.camera = f.camera; builder.build();
  const canonical = shader => shader.replace(/NodeBuffer_\d+/g, 'NodeBuffer');
  assert.equal(canonical(d.vertex), canonical(builder.vertexShader)); assert.equal(d.fragment, builder.fragmentShader);
  assert.match(d.vertex, /texture_2d<f32>/); assert.match(d.vertex, /texture_2d_array<f32>/);
  assert.match(d.vertex, /textureLoad\([^\n]*instanceIndex/);
  assert.ok(d.vertex.indexOf('textureLoad') < d.vertex.indexOf('.value[ instanceIndex ] * vec4<f32>( positionLocal'));
  const draw = f.owner.captureDraw(d, f.context);
  assert.equal(draw.textures.find(binding => binding.texture === f.object.morphTexture).isSampledTexture, true);
  assert.equal(draw.textures.some(binding => binding.isSampler && !binding.isSampledTexture), false);
  assert.equal(d.instanceCapacity, 4);
  assert.ok(d.groups.flatMap(group => group.entries).some(entry =>
    entry.texture?.viewDimension === '2d' && entry.texture.sampleType === 'unfilterable-float'));
});
test('native instance morph graph keys retain weight uploads and rebuild source texture/count branches', t => {
  const f = instancedMorphRig(t, {uniformInfluences: true});
  f.object.count = 1; f.compile(); f.object.count = 4;
  const d = f.compile();
  f.object.morphTexture.image.data[1] = -.75; f.object.morphTexture.needsUpdate = true;
  f.object.count = 2; assert.equal(f.compile(), d);
  f.object.morphTexture = f.object.morphTexture.clone(); f.object.morphTexture.needsUpdate = true;
  assert.throws(() => f.owner.captureDraw(d, f.context), {code: 'THREE_NODE_PROGRAM_CHANGED'});
  const replaced = f.compile(); assert.notEqual(replaced, d);
  assert.equal(f.owner.captureDraw(replaced, f.context).textures.some(binding => binding.texture === f.object.morphTexture), true);
  f.object.count = 1;
  assert.throws(() => f.owner.captureDraw(replaced, f.context), {code: 'THREE_NODE_PROGRAM_CHANGED'});
  const uniform = f.compile();
  assert.equal(f.owner.captureDraw(uniform, f.context).textures.some(binding => binding.texture === f.object.morphTexture), false);
  assert.deepEqual(uniformValues(f.owner.capture(uniform, f.context), morphMember(uniform)), [.25, 0, 0, 0, .5, 0, 0, 0]);
  f.object.count = 3;
  const textured = f.compile(); assert.notEqual(textured, uniform);
  assert.equal(f.owner.captureDraw(textured, f.context).textures.some(binding => binding.texture === f.object.morphTexture), true);
});
test('instance morph structural changes during node updates reject stale captured texture bindings', t => {
  const f = instancedMorphRig(t); let updates = 0;
  f.material.colorNode = N.uniform(new THREE.Color(.2, .4, .6)).onObjectUpdate(() => {
    updates++; f.object.morphTexture = f.object.morphTexture.clone();
  });
  const d = f.compile();
  assert.throws(() => f.owner.captureDraw(d, f.context), {code: 'THREE_NODE_PROGRAM_CHANGED'});
  assert.equal(updates, 1);
});
test('instanced morphs preserve source influence prerequisites and reject unsupported weight textures before callbacks', t => {
  for (const change of [
    object => { object.geometry.morphTargetsRelative = false; },
    object => { object.count = 1; },
    object => { object.morphTexture = new THREE.CubeTexture(); },
    object => { object.morphTargetInfluences = [.5]; },
  ]) {
    const f = instancedMorphRig(t); let updates = 0;
    f.material.colorNode = N.uniform(new THREE.Color()).onObjectUpdate(() => { updates++; });
    change(f.object);
    assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_OBJECT'}); assert.equal(updates, 0);
  }
});
test('managed uniform arrays retain source scalar/vector/color/matrix padding and current values', t => {
  const cases = [
    ['float', [1, 2], Float32Array, [1, 0, 0, 0, 2, 0, 0, 0], value => value.element(0)],
    ['int', [-1, 2], Int32Array, [-1, 0, 0, 0, 2, 0, 0, 0], value => value.element(0).toFloat()],
    ['uint', [0xffffffff, 17], Uint32Array, [0xffffffff, 0, 0, 0, 17, 0, 0, 0], value => value.element(0).toFloat()],
    ['vec2', [new THREE.Vector2(1, 2)], Float32Array, [1, 2, 0, 0], value => value.element(0).x],
    ['color', [new THREE.Color(.25, .5, .75)], Float32Array, [.25, .5, .75, 0], value => value.element(0)],
    ['mat3', [new THREE.Matrix3().set(1, 2, 3, 4, 5, 6, 7, 8, 9)], Float32Array,
      [1, 4, 7, 0, 2, 5, 8, 0, 3, 6, 9, 0, 0, 0, 0, 1], value => value.element(0).mul(N.vec3(1))],
  ];
  for (const [type, array, Scalar, expected, use] of cases) {
    const f = rig(t), values = N.uniformArray(array, type).setName('managedArray'); f.material.colorNode = use(values);
    const d = f.compile(), member = uniformMember(d, 'managedArray');
    const first = f.owner.capture(d, f.context); assert.deepEqual(uniformValues(first, member, Scalar), expected);
    assert.equal(f.compile(), d);
    if (type === 'float') {
      values.array = [3, 4]; const second = f.owner.capture(d, {...f.context, renderId: 2});
      assert.deepEqual(uniformValues(second, member), [3, 0, 0, 0, 4, 0, 0, 0]);
      assert.deepEqual(uniformValues(first, member), expected);
    }
  }
});
test('real pinned node graphs preserve native WGSL groups, attributes and linear output', t => {
  const f = rig(t), d = f.compile();
  assert.equal(d.nodeProgram, true); assert.equal('reflection' in d, false);
  assert.match(d.vertex, /@vertex\s+fn main/); assert.match(d.fragment, /@fragment\s+fn main/);
  assert.match(d.fragment, /object\.testTint/); assert.doesNotMatch(d.fragment, /sRGBTransferOETF|LinearTosRGB/);
  assert.deepEqual(d.groups.map(g => g.name), ['render', 'object']);
  assert.deepEqual(d.attributes, [{name: 'position', location: 0, locations: 1, components: 3, scalar: 'float'}]);
  const captured = f.owner.capture(d, f.context);
  for (const v of [.25, .5, .75, .125]) assert.ok(floats(captured).includes(v));
  assert.equal(hasThreeNodeProgram(f.material), true);
  assert.equal(hasThreeNodeProgram(new THREE.MeshBasicNodeMaterial()), false);
});
for (const slot of ['opacityNode', 'outputNode'])
test(`world-space opacity via ${slot} binds the view at its packet base, independently of object updates`, t => {
  const f = rig(t);
  f.material.transparent = true;
  f.material.depthWrite = false;
  const alpha = N.positionWorld.xz.distance(0).oneMinus().clamp();
  f.material[slot] = slot === 'outputNode' ? N.vec4(N.positionWorld, alpha) : alpha;
  const d = f.compile();
  const view = d.groups.find(group => group.name === 'render');
  const local = d.groups.find(group => group.name === 'object');
  assert.equal(view.entries.find(entry => entry.buffer)?.buffer.hasDynamicOffset, false);
  assert.equal(local.entries.find(entry => entry.buffer)?.buffer.hasDynamicOffset, true);
  const first = f.owner.capture(d, f.context), saved = first.map(bytes => bytes.slice());
  f.camera.aspect = 1.5;
  f.camera.updateProjectionMatrix();
  const second = f.owner.capture(d, {...f.context, renderId: 2});
  assert.notDeepEqual(second[view.index], first[view.index]);
  assert.deepEqual(first, saved);
});
test('uniform value edits reuse the program while old packets remain immutable', t => {
  const f = rig(t), d = f.compile(), first = f.owner.capture(d, f.context), saved = first.map(b => b.slice());
  f.tint.value.setRGB(.875, .625, .375); f.shift.value = .75;
  assert.equal(f.compile(), d);
  const second = f.owner.capture(d, {...f.context, renderId: 2});
  assert.deepEqual(first, saved); assert.ok(floats(second).includes(.875)); assert.notDeepEqual(second, first);
  f.material.colorNode = N.vec3(.3, .2, .1);
  assert.notEqual(f.compile(), d); assert.equal(f.owner.diagnostics.programs, 1);
});
test('authored BufferNodes retain all source bindings in aligned multi-buffer draw packets', t => {
  const f = rig(t);
  f.renderer._device = {limits: {minUniformBufferOffsetAlignment: 64}};
  const matrices = N.buffer(new Float32Array(32).fill(2), 'mat4', 2).setName('rawMatrices');
  const palette = N.buffer(new Float32Array(12).fill(3), 'vec4', 3).setName('rawPalette');
  const weights = N.buffer(new Float32Array(8).fill(5), 'vec4', 2).setName('rawWeights');
  f.material.positionNode = matrices.element(0).mul(N.vec4(N.positionLocal, 1)).xyz.add(palette.element(1).xyz);
  f.material.colorNode = palette.element(0).xyz.mul(weights.element(1).xyz).mul(f.tint);
  const d = f.compile(), packets = f.owner.capture(d, f.context), group = d.groups.find(value => value.name === 'object');
  assert.equal(group.uniforms.length, 5, 'three arrays retain four source stage bindings plus the ordinary uniform block');
  assert.deepEqual(group.uniforms.map(value => value.binding), group.entries.filter(value => value.buffer?.type === 'uniform').map(value => value.binding));
  let end = 0;
  for (const member of group.uniforms) {
    assert.equal(member.offset, Math.ceil(end / 64) * 64); assert.equal(member.offset % 64, 0);
    assert.equal(group.entries[member.binding].buffer.minBindingSize, member.byteLength);
    assert.ok(packets[group.index].subarray(end, member.offset).every(value => value === 0));
    end = member.offset + member.byteLength;
  }
  assert.equal(group.byteLength, end); assert.equal(packets[group.index].byteLength, end);
  const fragmentPalette = uniformMember(d, 'rawPalette'), vertexPalette = uniformMember(d, 'rawPalette', 'vertex');
  assert.notEqual(fragmentPalette.binding, vertexPalette.binding);
  for (const [name, stage, count, value] of [['rawMatrices', 'vertex', 32, 2], ['rawPalette', 'fragment', 12, 3],
    ['rawPalette', 'vertex', 12, 3], ['rawWeights', 'fragment', 8, 5]])
    assert.deepEqual(uniformValues(packets, uniformMember(d, name, stage)), Array(count).fill(value));
  assert.ok(d.groups.every(value => value.uniforms.length !== 1 || value.uniforms[0].offset === 0));
});
test('moving node uniforms copy changed words without new views per range or changing queued packets', t => {
  const f = rig(t), descriptor = f.compile();
  const capture = renderId => f.owner.capture(descriptor, {...f.context, renderId, frameId: renderId});
  const first = capture(1), saved = first.map(bytes => bytes.slice());
  const subarray = Uint8Array.prototype.subarray;
  let views = 0;
  t.mock.method(Uint8Array.prototype, 'subarray', function (...args) {
    views++; return Reflect.apply(subarray, this, args);
  });
  f.object.position.x = 12.75; f.object.updateMatrixWorld();
  f.tint.value.setRGB(.3125, .6875, .8125);
  const second = capture(2), moving = second.map(bytes => bytes.slice());
  f.shift.value = .4375;
  const third = capture(3);
  for (const value of [12.75, .3125, .6875, .8125]) {
    assert.ok(floats(second).includes(value));
    assert.ok(floats(third).includes(value));
  }
  assert.ok(floats(second).includes(.125));
  assert.ok(floats(third).includes(.4375));
  assert.deepEqual(first, saved); assert.deepEqual(second, moving);
  assert.equal(views, 0);
});
test('raw uniform arrays capture current data and compatible replacements without needsUpdate', t => {
  const f = rig(t), values = N.buffer(new Float32Array(8).fill(1), 'vec4', 2).setName('rawValues');
  f.material.fragmentNode = values.element(0);
  const d = f.compile(), member = uniformMember(d, 'rawValues'), first = f.owner.capture(d, f.context), saved = first.map(bytes => bytes.slice());
  values.value.fill(2); assert.equal(f.compile(), d);
  const second = f.owner.capture(d, {...f.context, renderId: 2});
  values.value = new Float32Array(8).fill(3); assert.equal(f.compile(), d);
  const third = f.owner.capture(d, {...f.context, renderId: 3}); values.value.fill(9);
  assert.deepEqual(uniformValues(first, member), Array(8).fill(1));
  assert.deepEqual(uniformValues(second, member), Array(8).fill(2));
  assert.deepEqual(uniformValues(third, member), Array(8).fill(3)); assert.deepEqual(first, saved);
});
test('raw uniform partial ranges preserve zero initialization and previous GPU-visible bytes', t => {
  const f = rig(t), values = N.buffer(Float32Array.from([1, 2, 3, 4, 5, 6, 7, 8]), 'vec4', 2).setName('rawRanges');
  values.addUpdateRange(1, 2); f.material.fragmentNode = values.element(0);
  const d = f.compile(), member = uniformMember(d, 'rawRanges'), first = f.owner.capture(d, f.context);
  assert.deepEqual(uniformValues(first, member), [0, 2, 3, 0, 0, 0, 0, 0]); assert.deepEqual(values.updateRanges, []);
  values.value.fill(9); values.addUpdateRange(4, 2); values.addUpdateRange(6, 2);
  const second = f.owner.capture(d, {...f.context, renderId: 2});
  assert.deepEqual(uniformValues(second, member), [0, 2, 3, 0, 9, 9, 9, 9]);
  values.value = new Float32Array(8).fill(6); values.addUpdateRange(0, 1);
  assert.equal(f.compile(), d);
  const third = f.owner.capture(d, {...f.context, renderId: 3});
  assert.deepEqual(uniformValues(third, member), [6, 2, 3, 0, 9, 9, 9, 9]);
  assert.deepEqual(uniformValues(first, member), [0, 2, 3, 0, 0, 0, 0, 0]);
  assert.deepEqual(uniformValues(f.owner.capture(d, {...f.context, renderId: 4}), member), Array(8).fill(6));
});
test('cross-stage raw buffer bindings consume shared ranges in pinned source order', t => {
  const f = rig(t), values = N.buffer(Float32Array.from([1, 2, 3, 4, 5, 6, 7, 8]), 'vec4', 2).setName('rawStages');
  f.material.positionNode = N.positionLocal.add(values.element(0).xyz); f.material.fragmentNode = values.element(1);
  values.addUpdateRange(0, 4);
  const d = f.compile(), fragment = uniformMember(d, 'rawStages'), vertex = uniformMember(d, 'rawStages', 'vertex');
  assert.equal(fragment.group, vertex.group); assert.ok(fragment.binding < vertex.binding);
  const first = f.owner.capture(d, f.context);
  assert.deepEqual(uniformValues(first, fragment), [1, 2, 3, 4, 0, 0, 0, 0]);
  assert.deepEqual(uniformValues(first, vertex), [1, 2, 3, 4, 5, 6, 7, 8]);
  values.value.fill(9); values.addUpdateRange(4, 4);
  const second = f.owner.capture(d, {...f.context, renderId: 2});
  assert.deepEqual(uniformValues(second, fragment), [1, 2, 3, 4, 9, 9, 9, 9]);
  assert.deepEqual(uniformValues(second, vertex), Array(8).fill(9));
});
test('raw custom uniform groups retain source version-gated uploads', t => {
  const f = rig(t), group = N.uniformGroup('manualPalette'), values = N.buffer(new Float32Array(8).fill(1), 'vec4', 2).setName('manualValues').setGroup(group);
  f.material.fragmentNode = values.element(0);
  const d = f.compile(), member = uniformMember(d, 'manualValues'); f.owner.capture(d, f.context);
  values.value.fill(2); values.addUpdateRange(0, 1);
  assert.deepEqual(uniformValues(f.owner.capture(d, {...f.context, renderId: 2}), member), Array(8).fill(1));
  assert.equal(values.updateRanges.length, 1, 'skipped source groups do not consume update ranges');
  group.needsUpdate = true;
  assert.deepEqual(uniformValues(f.owner.capture(d, {...f.context, renderId: 3}), member), [2, 1, 1, 1, 1, 1, 1, 1]);
  assert.deepEqual(values.updateRanges, []);
});
test('raw uniform layouts retain matrix padding, integer bytes and an omitted final vec3 padding word', t => {
  for (const [type, Type, stride] of [['vec3', Float32Array, 4], ['color', Float32Array, 4], ['vec4', Float32Array, 4],
    ['ivec3', Int32Array, 4], ['ivec4', Int32Array, 4], ['uvec3', Uint32Array, 4], ['uvec4', Uint32Array, 4],
    ['mat2', Float32Array, 4], ['mat3', Float32Array, 12], ['mat4', Float32Array, 16]]) {
    const f = rig(t), values = N.buffer(new Type(2 * stride).fill(7), type, 2).setName('rawLayout');
    if (type.startsWith('mat')) {
      const count = Number(type.at(-1)), vector = count === 2 ? N.positionLocal.xy : count === 3 ? N.positionLocal : N.vec4(N.positionLocal, 1);
      const transformed = values.element(1).mul(vector);
      f.material.positionNode = count === 2 ? N.vec3(transformed, 0) : transformed.xyz;
    } else f.material.fragmentNode = N.vec4(values.element(1));
    const d = f.compile(), member = uniformMember(d, 'rawLayout', type.startsWith('mat') ? 'vertex' : 'fragment');
    assert.deepEqual(uniformValues(f.owner.capture(d, f.context), member, Type), Array(2 * stride).fill(7), type);
  }
  const f = rig(t), backing = new Float32Array(12), view = new Float32Array(backing.buffer, 4, 7); view.fill(4);
  const values = N.buffer(view, 'vec3', 2).setName('rawTail'); f.material.fragmentNode = N.vec4(values.element(1), 1);
  const d = f.compile(), member = uniformMember(d, 'rawTail');
  assert.equal(member.byteLength, 32); assert.deepEqual(uniformValues(f.owner.capture(d, f.context), member), [4, 4, 4, 4, 4, 4, 4, 0]);
  values.value = new Float32Array(8).fill(6); assert.equal(f.compile(), d); f.owner.capture(d, {...f.context, renderId: 2});
  values.value = view; assert.equal(f.compile(), d);
  assert.deepEqual(uniformValues(f.owner.capture(d, {...f.context, renderId: 3}), member), [4, 4, 4, 4, 4, 4, 4, 6]);
});
test('raw buffer structural changes and Fn-created uniform aliases invalidate before callbacks', t => {
  const f = rig(t), nodes = {}; let shared = true, updates = 0;
  f.material.positionNode = null; f.material.colorNode = null;
  f.material.vertexNode = N.vec4(N.attribute('position', 'vec3'), 1);
  f.material.fragmentNode = N.Fn(() => {
    nodes.left ??= N.buffer(new Float32Array(8).fill(1), 'vec4', 2);
    nodes.right ??= N.buffer(nodes.left.value, 'vec4', 2);
    nodes.left.getUniformHash = () => 'left-uniform';
    nodes.right.getUniformHash = () => shared ? 'left-uniform' : 'right-uniform';
    return nodes.left.element(0).add(nodes.right.element(1));
  })();
  const aliased = f.compile(); assert.equal(aliased.groups.flatMap(group => group.uniforms).length, 1);
  shared = false;
  assert.throws(() => f.owner.capture(aliased, f.context), {code: 'THREE_NODE_PROGRAM_CHANGED'});
  const split = f.compile(); assert.notEqual(split, aliased); assert.equal(split.groups.flatMap(group => group.uniforms).length, 2);
  nodes.right.value = new Float32Array(8).fill(2); assert.equal(f.compile(), split, 'typed-array identity never aliases source BufferNodes');
  // r186 retains a RenderObject until one of its key inputs changes; an
  // unversioned alias edit is refused by the capture check, then rebuilt.
  shared = true; assert.throws(() => f.owner.capture(split, f.context), {code: 'THREE_NODE_PROGRAM_CHANGED'});
  assert.notEqual(f.compile(), split);
  f.material.fragmentNode = N.vec4(nodes.left.element(0).xyz, 1).mul(N.uniform(1).onObjectUpdate(() => { updates++; return 1; }));
  const initial = f.compile(); nodes.left.bufferCount = 1;
  assert.throws(() => f.owner.capture(initial, f.context), {code: 'THREE_NODE_PROGRAM_CHANGED'}); assert.equal(updates, 0);
  const counted = f.compile(); nodes.left.nodeType = nodes.left.bufferType = 'vec3';
  assert.throws(() => f.owner.capture(counted, f.context), {code: 'THREE_NODE_PROGRAM_CHANGED'});
  const typed = f.compile(); nodes.left.setGroup(N.uniformGroup('differentGroup', 2, 'object'));
  assert.throws(() => f.owner.capture(typed, f.context), {code: 'THREE_NODE_PROGRAM_CHANGED'}); assert.notEqual(f.compile(), typed);
});
test('raw buffer updates may replace compatible arrays but cannot change captured layouts', t => {
  const f = rig(t), values = N.buffer(new Float32Array(8), 'vec4', 2).setName('updatedRaw'); let next = new Float32Array(8).fill(3), calls = 0;
  const gain = N.uniform(1).onObjectUpdate(() => { calls++; values.value = next; return 1; });
  f.material.fragmentNode = values.element(0).mul(gain);
  const d = f.compile(), member = uniformMember(d, 'updatedRaw');
  assert.deepEqual(uniformValues(f.owner.capture(d, f.context), member), Array(8).fill(3));
  next = new Float32Array(12); assert.throws(() => f.owner.capture(d, {...f.context, renderId: 2}), {code: 'THREE_NODE_PROGRAM_CHANGED'});
  assert.equal(calls, 2);
  assert.throws(() => f.owner.capture(d, {...f.context, renderId: 3}), {code: 'THREE_NODE_PROGRAM_CHANGED'});
  assert.equal(calls, 2, 'already stale layouts refuse before observable updates');
});
test('invalid raw uniform arrays and read-only writes refuse before source updates', t => {
  const mutations = [node => { node.value = new Float64Array(8); }, node => { node.value = new Uint32Array(8); },
    node => { node.value = new Float32Array(3); }, node => { node.bufferCount = 0; }, node => { node.bufferCount = 2.5; },
    node => { node.nodeType = 'float'; }, node => { node.nodeType = 'vec2'; }, node => { node.nodeType = 'bvec4'; },
    node => { node.value = new Float32Array(new SharedArrayBuffer(32)); },
    node => { node.value = new Float32Array(new ArrayBuffer(32, {maxByteLength: 64})); },
    node => { node.addUpdateRange(7, 2); }, node => { node.addUpdateRange(-1, 1); }, node => { node.addUpdateRange(0, .5); }];
  for (const mutate of mutations) {
    const f = rig(t), node = N.buffer(new Float32Array(8), 'vec4', 2); let updates = 0;
    f.material.fragmentNode = node.element(0).mul(N.uniform(1).onObjectUpdate(() => { updates++; return 1; }));
    const d = f.compile(); mutate(node);
    assert.throws(() => f.owner.capture(d, f.context), {code: 'THREE_NODE_PROGRAM_UNIFORM'});
    assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_UNIFORM'}); assert.equal(updates, 0);
  }
  const f = rig(t), node = N.buffer(new Float32Array(8), 'vec4', 2);
  f.material.fragmentNode = N.Fn(() => { node.element(0).assign(N.vec4(1)); return node.element(0); })();
  assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_UNIFORM'});
  f.material.fragmentNode = N.Fn(() => { const copy = node.element(0).toVar(); copy.assign(N.vec4(1)); return copy; })();
  assert.doesNotThrow(f.compile, 'a local copy remains writable');
});
test('uniform limits apply per binding and per pipeline while packed groups may exceed 64 KiB', t => {
  const f = rig(t), matrices = N.buffer(new Float32Array(16384), 'mat4', 1024).setName('largeMatrices');
  f.material.positionNode = matrices.element(0).mul(N.vec4(N.positionLocal, 1)).xyz;
  const d = f.compile(), group = d.groups.find(value => value.byteLength > 65536);
  assert.ok(group); assert.ok(group.uniforms.every(member => member.byteLength <= 65536));
  assert.equal(f.owner.capture(d, f.context)[group.index].byteLength, group.byteLength);
  f.renderer._device = {limits: {maxDynamicUniformBuffersPerPipelineLayout: 2}};
  f.material.needsUpdate = true;
  const mixed = f.compile(), uniforms = mixed.groups.flatMap(g => g.entries)
    .filter(entry => entry.buffer?.type === 'uniform');
  assert.equal(uniforms.filter(entry => entry.buffer.hasDynamicOffset).length, 2);
  assert.ok(uniforms.some(entry => entry.buffer.hasDynamicOffset === false));
  assert.deepEqual(mixed.groups.map(g => g.uniforms), d.groups.map(g => g.uniforms));
  f.renderer._device = {limits: {maxUniformBuffersPerShaderStage: 1}};
  f.material.needsUpdate = true;
  assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_LIMIT'});
  f.renderer._device = {limits: {maxUniformBufferBindingSize: 65520}};
  assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_LIMIT'});
  const bounded = rig(t, {maxUniformBytes: 65536}); bounded.material.positionNode = matrices.element(0).mul(N.vec4(N.positionLocal, 1)).xyz;
  assert.throws(bounded.compile, {code: 'THREE_NODE_PROGRAM_LIMIT'});
});
test('Standard nodes retain source direct-light PBR, authored surface uniforms and the real RG16F DFG resource', t => {
  const f = pbrRig(t);
  f.material.metalnessNode = N.uniform(.375).setName('pbrMetalness');
  f.material.roughnessNode = N.uniform(.625).setName('pbrRoughness');
  f.material.emissiveNode = N.vec3(.015625, 0, 0);
  f.material.normalNode = N.normalView;
  const d = f.compile(), draw = f.owner.captureDraw(d, f.context);
  assert.match(d.fragment, /fn D_GGX/); assert.match(d.fragment, /fn V_GGX_SmithCorrelated/);
  assert.match(d.fragment, /object\.pbrMetalness/); assert.match(d.fragment, /object\.pbrRoughness/);
  assert.ok(floats(draw.uniforms).includes(.375)); assert.ok(floats(draw.uniforms).includes(.625));
  const sampled = draw.textures.filter(binding => binding.isSampledTexture);
  assert.equal(sampled.length, 1);
  const lut = sampled[0].texture;
  assert.ok(lut instanceof THREE.DataTexture); assert.equal(lut.name, 'DFG_LUT');
  assert.equal(lut.type, THREE.HalfFloatType); assert.equal(lut.format, THREE.RGFormat);
  assert.equal(lut.image.width, 16); assert.equal(lut.image.height, 16);
  assert.ok(lut.image.data instanceof Uint16Array); assert.equal(lut.image.data.length, 512);
  assert.equal(lut.minFilter, THREE.LinearFilter); assert.equal(lut.magFilter, THREE.LinearFilter);
  assert.equal(lut.generateMipmaps, false);
  assert.equal(draw.textures.filter(binding => binding.isSampler && !binding.isSampledTexture && binding.texture === lut).length, 1);
  const group = d.groups[sampled[0].group];
  assert.deepEqual(group.entries[sampled[0].binding].texture, {sampleType: 'float', viewDimension: '2d', multisampled: false});
  assert.equal(hasThreeNodeProgram(new THREE.MeshStandardNodeMaterial()), false);
  assert.equal(hasThreeNodeProgram(new THREE.MeshPhysicalNodeMaterial()), false);
  const saved = draw.uniforms.map(bytes => bytes.slice());
  f.material.metalnessNode.value = .875; f.material.roughnessNode.value = .25;
  assert.equal(f.compile(), d);
  const changed = f.owner.captureDraw(d, {...f.context, renderId: 2});
  assert.ok(floats(changed.uniforms).includes(.875)); assert.notDeepEqual(changed.uniforms, draw.uniforms);
  assert.deepEqual(draw.uniforms, saved); assert.equal(changed.textures[0].texture, lut);
});
test('Physical authored lobes keep the pinned shader functions and share DFG bindings with Standard', t => {
  const f = pbrRig(t, THREE.MeshPhysicalNodeMaterial), material = f.material;
  const values = {metalnessNode: .25, roughnessNode: .5, clearcoatNode: .75, clearcoatRoughnessNode: .125,
    sheenRoughnessNode: .625, iridescenceNode: .375, iridescenceIORNode: 1.375, iridescenceThicknessNode: 312,
    retroreflectivityNode: .5625, iorNode: 1.625, specularIntensityNode: .875};
  for (const [slot, value] of Object.entries(values)) material[slot] = N.uniform(value).setName(`physical_${slot}`);
  material.sheenNode = N.uniform(new THREE.Color(.125, .25, .375)).setName('physical_sheen');
  material.anisotropyNode = N.uniform(new THREE.Vector2(.5, .25)).setName('physical_anisotropy');
  material.specularColorNode = N.uniform(new THREE.Color(.75, .625, .5)).setName('physical_specular');
  material.clearcoatNormalNode = N.vec3(.125, 0, 1).normalize();
  const d = f.compile(), draw = f.owner.captureDraw(d, f.context);
  for (const pattern of [/fn D_Charlie/, /fn evalIridescence/, /fn D_GGX_Anisotropic/,
    /clearcoatSpecularDirect/, /Retroreflectivity/, /physical_anisotropy/, /physical_sheen/, /physical_specular/])
    assert.match(d.fragment, pattern);
  for (const [slot, value] of Object.entries(values)) {
    assert.match(d.fragment, new RegExp(`object\\.physical_${slot}`));
    assert.ok(floats(draw.uniforms).includes(value), slot);
  }
  assert.ok(d.attributes.some(attribute => attribute.name === 'uv'));
  const sampled = draw.textures.filter(binding => binding.isSampledTexture);
  assert.equal(sampled.length, 1, 'base and clearcoat DFG reads share the source texture binding');
  const standard = new THREE.MeshStandardNodeMaterial(); standard.colorNode = f.tint;
  const standardProgram = f.owner.compile(standard, f.object, {...f.context, material: standard});
  assert.equal(f.owner.textures(standardProgram).find(binding => binding.isSampledTexture).texture, sampled[0].texture);
});
for (const [feature, shader] of [['clearcoat', /clearcoatSpecularDirect/], ['sheen', /sheenSpecularDirect/],
  ['iridescence', /fn evalIridescence/], ['anisotropy', /fn D_GGX_Anisotropic/], ['retroreflectivity', /Retroreflectivity/]]) {
  test(`Physical ${feature} activation rebuilds the graph, while enabled value edits remain uniforms`, t => {
    const f = pbrRig(t, THREE.MeshPhysicalNodeMaterial), before = f.compile();
    assert.doesNotMatch(before.fragment, shader);
    f.material[feature] = .5;
    const enabled = f.compile(); assert.notEqual(enabled, before); assert.match(enabled.fragment, shader);
    const first = f.owner.capture(enabled, f.context), saved = first.map(bytes => bytes.slice());
    f.material[feature] = .75;
    assert.equal(f.compile(), enabled);
    const second = f.owner.capture(enabled, {...f.context, renderId: 2});
    assert.notDeepEqual(second, first); assert.deepEqual(first, saved);
    f.material[feature] = 0;
    const disabled = f.compile(); assert.notEqual(disabled, enabled); assert.doesNotMatch(disabled.fragment, shader);
    assert.equal(f.owner.diagnostics.programs, 1);
  });
}
test('PBR authored sampled values coexist with the source DFG and preserve mutable surface references', t => {
  const f = pbrRig(t, THREE.MeshPhysicalNodeMaterial), image = dataTexture(), sample = N.texture(image);
  f.material.colorNode = sample.rgb; f.material.roughnessNode = sample.a;
  f.material.clearcoat = .5; f.material.clearcoatNormalNode = N.normalMap(sample);
  const d = f.compile(), first = f.owner.captureDraw(d, f.context);
  assert.deepEqual(new Set(first.textures.map(binding => binding.texture.name)), new Set(['', 'DFG_LUT']));
  const saved = first.uniforms.map(bytes => bytes.slice());
  f.material.ior = 1.75; f.material.specularIntensity = .625;
  const replacement = dataTexture(); sample.value = replacement;
  assert.equal(f.compile(), d);
  const second = f.owner.captureDraw(d, {...f.context, renderId: 2});
  assert.ok(floats(second.uniforms).includes(1.75)); assert.ok(floats(second.uniforms).includes(.625));
  assert.ok(second.textures.some(binding => binding.texture === replacement));
  assert.ok(first.textures.some(binding => binding.texture === image)); assert.deepEqual(first.uniforms, saved);
});
test('PBR scene-color needs its copy owner and invalid environments refuse before source construction', t => {
  const f = pbrRig(t, THREE.MeshPhysicalNodeMaterial);
  f.material.transmission = .25;
  assert.throws(() => f.compile(), {code: 'THREE_NODE_PROGRAM_TRANSMISSION'});
  f.material.transmission = 0; f.material.transmissionNode = N.float(0);
  assert.throws(() => f.compile(), {code: 'THREE_NODE_PROGRAM_TRANSMISSION'});
  f.material.transmissionNode = null;
  for (const slot of ['thicknessNode', 'attenuationDistanceNode', 'attenuationColorNode']) {
    f.material[slot] = N.float(1);
    assert.doesNotThrow(() => f.compile()); f.material[slot] = null;
  }
  for (const slot of ['environment', 'environmentNode']) {
    f.scene[slot] = slot === 'environment' ? dataTexture() : N.texture(dataTexture());
    assert.throws(() => f.compile(), {code: 'THREE_NODE_PROGRAM_ENVIRONMENT'}); f.scene[slot] = null;
  }
  f.material.lights = false; f.scene.environment = dataTexture();
  assert.doesNotThrow(() => f.compile(), 'the source ignores scene lighting when material.lights is false');
});
test('matrix, integer and boolean uniforms retain padded native values', t => {
  const f = rig(t), transform = N.uniform(new THREE.Matrix3().set(2, 0, 0, 0, 3, 0, 0, 0, 4)).setName('testMatrix');
  const choice = N.uniform(true, 'bool').setName('testChoice'), value = N.uniform(7, 'int').setName('testInteger');
  f.material.positionNode = transform.mul(N.positionLocal);
  f.material.fragmentNode = N.vec4(N.select(choice, value.toFloat(), N.float(2)), 0, 0, 1);
  const d = f.compile(), packets = f.owner.capture(d, f.context);
  assert.match(d.vertex, /mat3x3<f32>/); assert.match(d.fragment, /i32/);
  assert.ok(floats(packets).includes(3)); assert.ok(floats(packets).includes(4));
  assert.ok(packets.some(b => Array.from(new Int32Array(b.buffer)).includes(7)));
});
test('custom float attributes keep builder-assigned locations', t => {
  const f = rig(t);
  f.object.geometry.setAttribute('weight', new THREE.Float32BufferAttribute([.1, .2, .3, .4], 1));
  f.material.fragmentNode = N.vec4(N.attribute('weight', 'float'), N.uv(), 1);
  const d = f.compile();
  assert.ok(d.attributes.some(a => a.name === 'weight' && a.components === 1));
  assert.ok(d.attributes.some(a => a.name === 'uv' && a.components === 2));
});
test('base unlit NodeMaterial supports clip-space vertex and fragment graphs with no uniform groups', t => {
  const f = rig(t), material = new THREE.NodeMaterial();
  material.vertexNode = N.vec4(N.attribute('position', 'vec3'), 1);
  material.fragmentNode = N.vec4(.25, .5, .75, 1);
  const d = f.owner.compile(material, f.object, f.context);
  assert.equal(d.groups.length, 0); assert.equal(d.attributes[0].name, 'position');
  assert.deepEqual(f.owner.capture(d, {...f.context, material}), []);
});
test('source NodeFrame preserves FRAME, RENDER and OBJECT updates and all context identities', t => {
  const f = rig(t), calls = {frame: 0, render: 0, object: 0}, seen = [];
  const nodes = Object.keys(calls).map(kind => {
    const node = N.uniform(0); node.updateType = kind;
    node.update = current => { calls[kind]++; seen.push({renderer: current.renderer, scene: current.scene,
      camera: current.camera, object: current.object, material: current.material, compute: current.compute}); node.value = calls[kind]; };
    return node;
  });
  f.material.colorNode = N.vec3(...nodes); const d = f.compile();
  f.owner.capture(d, f.context); f.owner.capture(d, f.context);
  assert.deepEqual(calls, {frame: 1, render: 1, object: 2});
  f.owner.capture(d, {...f.context, renderId: 2});
  assert.deepEqual(calls, {frame: 1, render: 2, object: 3});
  f.owner.capture(d, {...f.context, renderId: 3, frameId: 2});
  assert.deepEqual(calls, {frame: 2, render: 3, object: 4});
  for (const context of seen) assert.deepEqual(context, {renderer: f.renderer, scene: f.scene,
    camera: f.camera, object: f.object, material: f.material, compute: null});
});
test('before/current/after false returns retain the pinned retry-marker behavior', t => {
  const f = rig(t), node = N.uniform(0), calls = {before: 0, current: 0, after: 0};
  node.updateBeforeType = 'render'; node.updateType = 'render'; node.updateAfterType = 'render';
  node.updateBefore = () => ++calls.before === 1 ? false : undefined;
  node.update = () => { node.value = ++calls.current; return calls.current === 1 ? false : undefined; };
  node.updateAfter = () => ++calls.after === 1 ? false : undefined;
  f.material.colorNode = N.vec3(node); const d = f.compile();
  for (let i = 0; i < 3; i++) { f.owner.capture(d, f.context); f.owner.after(d, f.context); }
  assert.deepEqual(calls, {before: 2, current: 2, after: 2});
});
test('shared update references are updated once per render across distinct nodes', t => {
  const f = rig(t), reference = {}, a = N.uniform(.1), b = N.uniform(.2); let calls = 0;
  for (const node of [a, b]) { node.updateType = 'render'; node.updateReference = () => reference; node.update = () => { calls++; }; }
  f.material.colorNode = N.vec3(a, b, 0); const d = f.compile(); f.owner.capture(d, f.context);
  assert.equal(calls, 1);
});
test('same material on two objects captures different object-update values', t => {
  const f = rig(t), other = new THREE.Mesh(f.object.geometry, f.material); other.position.x = 2; other.updateMatrixWorld();
  f.material.colorNode = N.uniform(new THREE.Color()).onObjectUpdate(({object}, uniform) => uniform.value.setRGB(object === f.object ? .25 : .75, .5, 0));
  const d1 = f.compile(), d2 = f.owner.compile(f.material, other, {...f.context, object: other});
  const first = f.owner.capture(d1, f.context), second = f.owner.capture(d2, {...f.context, object: other});
  assert.ok(floats(first).includes(.25)); assert.ok(floats(second).includes(.75));
  assert.notDeepEqual(first, second);
});
test('the r186 numeric alphaTestNode uses source conversion and material invalidation', t => {
  const f = rig(t), m = f.material;
  f.context.sourceRenderContext = {id: 1};
  m.alphaTestNode = .5;
  const first = f.compile(), key = sourceMorphMaterialKey(f, m);
  assert.equal(first.fragment, sourceFogBuilder(f).fragmentShader);
  assert.match(first.fragment, /discard/);
  m.alphaTestNode = .25; m.needsUpdate = true;
  assert.equal(sourceMorphMaterialKey(f, m), key);
  assert.equal(f.compile(), first, 'the original nonzero literal stays in the source shader');
  let previous = first;
  for (const threshold of [0, null, .625, N.uniform(.75)]) {
    m.alphaTestNode = threshold; m.needsUpdate = true;
    const next = f.compile();
    assert.notEqual(next, previous);
    assert.equal(next.fragment, sourceFogBuilder(f).fragmentShader);
    assert.equal(m.alphaTestNode, threshold);
    previous = next;
  }
  assert.ok(floats(f.owner.capture(previous, f.context)).includes(.75));
  m.alphaTestNode = {};
  assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_GRAPH'});
});
test('Basic uses the shared object node once across color and emissive graph slots', t => {
  const f = rig(t), other = new THREE.Mesh(f.object.geometry, f.material), updates = [];
  class ObjectColor extends THREE.Node {
    constructor() {
      super('vec3');
      this.updateType = THREE.NodeUpdateType.OBJECT;
      this.tint = N.uniform(new THREE.Color());
    }
    setup() { return this.tint; }
    update({object}) { updates.push(object); this.tint.value.copy(object.color); }
  }
  const tint = new ObjectColor();
  f.object.color = new THREE.Color(.3125, 0, 0); other.color = new THREE.Color(0, .6875, 0);
  f.material.colorNode = tint.add(.125);
  f.material.emissiveNode = tint.mul(.375);
  const a = f.compile(), context = {...f.context, object: other}, b = f.owner.compile(f.material, other, context);
  assert.equal(a.fragment, sourceFogBuilder(f).fragmentShader);
  assert.equal(updates.length, 0);
  const first = f.owner.capture(a, f.context), saved = first.map(bytes => bytes.slice());
  const second = f.owner.capture(b, context);
  assert.deepEqual(updates, [f.object, other]);
  assert.ok(floats(first).includes(.3125)); assert.ok(floats(second).includes(.6875));
  assert.deepEqual(first, saved);
});
test('pinned sampled graphs preserve mixed binding slots and separate vertex/fragment visibility', t => {
  const f = rig(t), texture = dataTexture();
  f.material.fragmentNode = N.texture(texture).mul(.75);
  f.material.positionNode = N.positionLocal.add(N.texture(texture).r.mul(.1));
  const d = f.compile(), group = d.groups.find(group => group.name === 'object');
  assert.deepEqual(group.entries.map(entry => [entry.binding, entry.buffer ? 'uniform' : entry.texture ? 'texture' : 'sampler', entry.visibility]),
    [[0, 'sampler', 2], [1, 'texture', 2], [2, 'uniform', 7], [3, 'sampler', 1], [4, 'texture', 1]]);
  assert.equal(group.entries[2].buffer.minBindingSize, group.byteLength);
  assert.match(d.vertex, /@binding\( 4 \).*@group\( 1 \)/); assert.match(d.vertex, /textureSampleLevel/);
  assert.match(d.fragment, /@binding\( 1 \).*@group\( 1 \)/); assert.match(d.fragment, /textureSample\(/);
  const captured = f.owner.captureDraw(d, f.context);
  assert.deepEqual(captured.uniforms.map(bytes => bytes.byteLength), d.groups.map(group => group.byteLength));
  assert.deepEqual(captured.textures.map(value => [value.group, value.binding, value.isSampledTexture]),
    [[1, 0, false], [1, 1, true], [1, 3, false], [1, 4, true]]);
  assert.ok(captured.textures.every(value => value.texture === texture && value.isSampler && value.store === false));
});
test('resource-only groups and nearest texture loads retain native binding cardinality', t => {
  for (const linear of [true, false]) {
    const f = rig(t), texture = dataTexture({linear}), material = new THREE.NodeMaterial();
    material.vertexNode = N.vec4(N.attribute('position', 'vec3'), 1);
    material.fragmentNode = N.texture(texture, N.vec2(.25, .75)).setUpdateMatrix(false);
    const d = f.owner.compile(material, f.object, f.context), captured = f.owner.captureDraw(d, {...f.context, material});
    assert.equal(d.groups.length, 1); assert.equal(d.groups[0].byteLength, 0);
    assert.equal(d.groups[0].entries.some(entry => entry.buffer), false);
    assert.equal(d.groups[0].entries.length, linear ? 2 : 1);
    assert.equal(captured.uniforms.length, 1); assert.equal(captured.uniforms[0].byteLength, 0);
    assert.equal(captured.textures.length, linear ? 2 : 1);
    assert.match(d.fragment, linear ? /textureSample\(/ : /textureLoad\(/);
  }
});
test('source texture channel, UV matrix and native color-space metadata survive capture', t => {
  const f = rig(t), texture = dataTexture(); texture.channel = 1; texture.colorSpace = THREE.SRGBColorSpace;
  texture.repeat.set(2, 3); texture.offset.set(.125, .375);
  f.object.geometry.setAttribute('uv1', f.object.geometry.attributes.uv);
  const inspected = [];
  f.renderer._getSampledTextureInputs = () => ({layoutOf(binding) {
    inspected.push(binding.texture); return {texture: {sampleType: 'float', viewDimension: '2d', multisampled: false}};
  }});
  f.material.colorNode = N.texture(texture);
  const d = f.compile(), first = f.owner.captureDraw(d, f.context), saved = first.uniforms.map(bytes => bytes.slice());
  assert.ok(d.attributes.some(attribute => attribute.name === 'uv1'));
  assert.equal(d.attributes.some(attribute => attribute.name === 'uv'), false);
  for (const value of [2, 3, .125, .375]) assert.ok(floats(first.uniforms).includes(value));
  assert.ok(inspected.length > 0 && inspected.every(value => value === texture));
  assert.equal(first.textures[0].texture.colorSpace, THREE.SRGBColorSpace);
  // Source native shaders use the sampled texture view's color conversion.
  assert.doesNotMatch(d.fragment, /sRGBTransferEOTF/);
  texture.offset.x = .625;
  const second = f.owner.captureDraw(d, {...f.context, renderId: 2});
  assert.equal(f.compile(), d); assert.ok(floats(second.uniforms).includes(.625));
  assert.deepEqual(first.uniforms, saved);
});
test('compatible byte/half-float texture replacement reuses shaders and captures each logical update exactly once', t => {
  const f = rig(t), a = dataTexture(), b = dataTexture({type: THREE.HalfFloatType}), sampled = N.texture(a), contexts = [];
  b.offset.x = .75; let after = 0;
  const gain = N.uniform(.5).onObjectUpdate(frame => { contexts.push(frame.object); return .5; });
  gain.updateAfterType = 'object'; gain.updateAfter = () => { after++; };
  f.material.colorNode = sampled.mul(gain);
  const d = f.compile(); assert.equal(f.owner.textures(d)[0].texture, a); assert.equal(contexts.length, 0);
  const first = f.owner.captureDraw(d, f.context); f.owner.after(d, f.context);
  sampled.value = b; assert.equal(f.compile(), d);
  const second = f.owner.captureDraw(d, {...f.context, renderId: 2}); f.owner.after(d, {...f.context, renderId: 2});
  assert.ok(first.textures.every(binding => binding.texture === a));
  assert.ok(second.textures.every(binding => binding.texture === b));
  assert.ok(floats(second.uniforms).includes(.75)); assert.equal(contexts.length, 2); assert.equal(after, 2);
  assert.deepEqual(contexts, [f.object, f.object]);
  f.owner.textures(d); assert.equal(contexts.length, 2);
});
test('filterable Float32 replacements retain the validated color layout without changing precision', t => {
  const f = rig(t), a = dataTexture(), b = dataTexture({type: THREE.FloatType}), sampled = N.texture(a);
  f.renderer.hasFeature = name => name === 'float32-filterable';
  f.material.colorNode = sampled;
  const d = f.compile(), first = f.owner.captureDraw(d, f.context);
  sampled.value = b;
  assert.equal(f.compile(), d);
  const second = f.owner.captureDraw(d, {...f.context, renderId: 2});
  assert.ok(first.textures.every(binding => binding.texture === a));
  assert.ok(second.textures.every(binding => binding.texture === b && binding.texture.type === THREE.FloatType));
  for (const group of d.groups) for (const entry of group.entries) if (entry.texture)
    assert.equal(entry.texture.sampleType, 'float');
  f.renderer._getSampledTextureInputs = () => ({layoutOf: () => ({texture:
    {sampleType: 'unfilterable-float', viewDimension: '2d', multisampled: false}})});
  assert.throws(() => f.owner.captureDraw(d, f.context), {code: 'THREE_NODE_PROGRAM_TEXTURE'});
});
test('unfilterable Float32 replacements still require a distinct native program layout', t => {
  const f = rig(t), a = dataTexture({linear: false}), b = dataTexture({linear: false, type: THREE.FloatType});
  const sampled = N.texture(a); f.material.colorNode = sampled;
  const first = f.compile(); sampled.value = b;
  assert.throws(() => f.owner.captureDraw(first, f.context), {code: 'THREE_NODE_PROGRAM_CHANGED'});
  const next = f.compile(); assert.notEqual(next, first);
  assert.ok(next.groups.some(group => group.entries.some(entry => entry.texture?.sampleType === 'unfilterable-float')));
  assert.match(next.fragment, /textureLoad/);
});
test('an empty material map layout still checks late slots and the live normal mode across updates', t => {
  const f = rig(t);
  f.material.normalMapType = THREE.TangentSpaceNormalMap;
  const descriptor = f.compile();
  f.owner.captureDraw(descriptor, f.context);
  f.material.normalMapType = THREE.ObjectSpaceNormalMap;
  assert.throws(() => f.owner.captureDraw(descriptor, f.context), /material map slots/);
  f.material.normalMapType = THREE.TangentSpaceNormalMap;
  const update = f.frame.updateNode;
  f.frame.updateNode = function (node) {
    f.material.thicknessMap ??= dataTexture();
    return update.call(this, node);
  };
  assert.throws(() => f.owner.captureDraw(descriptor, f.context), /material map slots/);
  assert.ok(f.material.thicknessMap);
});
test('texture aliases and UV channels invalidate programs while filter classification follows material invalidation', t => {
  const f = rig(t), a = dataTexture(), b = dataTexture(), left = N.texture(a), right = N.texture(a);
  f.material.colorNode = left.add(right);
  const initial = f.compile(); assert.equal(f.owner.textures(initial).length, 2);
  right.value = b;
  assert.throws(() => f.owner.captureDraw(initial, f.context), {code: 'THREE_NODE_PROGRAM_CHANGED'});
  const split = f.compile(); assert.notEqual(split, initial); assert.equal(f.owner.textures(split).length, 4);
  b.minFilter = b.magFilter = THREE.NearestFilter;
  b.needsUpdate = true;
  assert.equal(f.compile(), split, 'a texture upload retains the constructed source sampling path');
  b.dispose();
  assert.equal(f.compile(), split, 'texture disposal alone does not invalidate the source material program');
  assert.equal(f.owner.captureDraw(split, f.context).textures.length, 4);
  f.material.needsUpdate = true;
  const nearest = f.compile(); assert.notEqual(nearest, split); assert.equal(f.owner.textures(nearest).length, 3);
  f.object.geometry.setAttribute('uv1', f.object.geometry.attributes.uv); b.channel = 1;
  const channel = f.compile(); assert.notEqual(channel, nearest); assert.ok(channel.attributes.some(attribute => attribute.name === 'uv1'));
});
test('render-target texture identity and explicit UVs use the native single-sampled layout', t => {
  const f = rig(t), target = new THREE.RenderTarget(4, 4); target.texture.channel = 3;
  f.material.fragmentNode = N.texture(target.texture, N.uv().yx).level(0);
  const d = f.compile(), captured = f.owner.captureDraw(d, f.context);
  assert.ok(captured.textures.every(binding => binding.texture === target.texture));
  assert.equal(d.attributes.some(attribute => attribute.name === 'uv3'), false);
  assert.match(d.fragment, /textureSampleLevel/); assert.doesNotMatch(d.fragment, /flipY/);
  for (const group of d.groups) for (const entry of group.entries) if (entry.texture)
    assert.deepEqual(entry.texture, {sampleType: 'float', viewDimension: '2d', multisampled: false});
});
test('callback texture edits cannot silently retain an incompatible compiled layout', t => {
  const f = rig(t), texture = dataTexture(), sampled = N.texture(texture); let updates = 0;
  f.object.geometry.setAttribute('uv1', f.object.geometry.attributes.uv);
  const gain = N.uniform(.5).onObjectUpdate(() => { updates++; texture.channel = 1; return .5; });
  f.material.colorNode = sampled.mul(gain); const d = f.compile();
  assert.throws(() => f.owner.captureDraw(d, f.context), {code: 'THREE_NODE_PROGRAM_CHANGED'}); assert.equal(updates, 1);
  const next = f.compile(); assert.notEqual(next, d); f.owner.captureDraw(next, f.context); assert.equal(updates, 2);
});
test('unsupported texture families, actual borrowed layouts and device binding limits refuse explicitly', t => {
  const f = rig(t);
  const values = [new THREE.CubeTexture(), new THREE.Data3DTexture(new Uint8Array(4), 1, 1, 1),
    new THREE.StorageTexture(1, 1), dataTexture({type: THREE.FloatType})];
  const integral = dataTexture(); integral.type = THREE.UnsignedIntType; integral.format = THREE.RGBAIntegerFormat; values.push(integral);
  const video = dataTexture(); video.isVideoTexture = true; values.push(video);
  for (const texture of values) { f.material.colorNode = N.texture(texture); assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_TEXTURE'}); }
  const a = dataTexture(); f.material.colorNode = N.texture(a);
  f.renderer._getSampledTextureInputs = () => ({layoutOf: () => ({texture: {sampleType: 'unfilterable-float', viewDimension: '2d', multisampled: false}})});
  assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_TEXTURE'});
  delete f.renderer._getSampledTextureInputs;
  f.renderer._device = {limits: {maxSampledTexturesPerShaderStage: 1}};
  f.material.colorNode = N.texture(a).add(N.texture(dataTexture()));
  assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_LIMIT'});
});
test('detached depth graphs retain source WGSL and read-only sampling modes', t => {
  for (const [type, mode] of [[THREE.UnsignedIntType, 'sample'], [THREE.UnsignedIntType, 'load'],
    [THREE.UnsignedIntType, 'compare'], [THREE.FloatType, 'load']]) {
    const f = rig(t), depth = new THREE.DepthTexture(4, 4, type);
    if (mode !== 'load') depth.minFilter = depth.magFilter = THREE.LinearFilter;
    const layout = {sampleType: 'depth', viewDimension: '2d', multisampled: false};
    f.renderer.hasCompatibility = name => name === THREE.Compatibility.TEXTURE_COMPARE;
    f.renderer._getSampledTextureInputs = () => ({layoutOf: binding => {
      assert.equal(binding.texture, depth); return {texture: layout};
    }});
    if (mode === 'compare') depth.compareFunction = THREE.LessEqualCompare;
    const sampled = N.texture(depth, N.uv());
    f.material.colorNode = N.vec3(mode === 'load' ? N.textureLoad(depth, N.ivec2(0))
      : mode === 'compare' ? sampled.compare(.5) : sampled.level(0));
    const d = f.compile(), source = new THREE.WGSLNodeBuilder(f.object, f.renderer);
    source.scene = f.scene; source.camera = f.camera; source.build();
    assert.equal(d.fragment, source.fragmentShader);
    assert.match(d.fragment, /texture_depth_2d/);
    assert.match(d.fragment, mode === 'load' ? /textureLoad/ : mode === 'compare' ? /textureSampleCompare/ : /textureSampleLevel/);
    const captured = f.owner.captureDraw(d, f.context).textures;
    assert.equal(captured.length, mode === 'load' ? 1 : 2);
    assert.ok(captured.every(binding => binding.texture === depth && binding.store === false && binding.comparison === (mode === 'compare')));
    const entries = d.groups.flatMap(group => group.entries);
    assert.deepEqual(entries.filter(entry => entry.texture).map(entry => entry.texture), [layout]);
    assert.deepEqual(entries.filter(entry => entry.sampler).map(entry => entry.sampler.type),
      mode === 'load' ? [] : [mode === 'compare' ? 'comparison' : 'non-filtering']);
    assert.equal(depth.renderTarget, null); assert.equal(depth.version, 0);
  }
});
test('native storage preserves source stage aliases and forces read-only graphics bindings', t => {
  const f = rig(t), attribute = new THREE.StorageBufferAttribute(4, 4), storage = N.storage(attribute, 'vec3', 4);
  f.material.positionNode = N.positionLocal.add(storage.element(N.vertexIndex));
  f.material.colorNode = storage.element(0);
  const d = f.compile(), bindings = f.owner.storage(d), captured = f.owner.captureDraw(d, f.context);
  assert.equal(storage.access, 'readWrite', 'graphics admission does not mutate the shared compute node');
  assert.match(d.vertex, /var<storage,\s*read>/); assert.match(d.fragment, /var<storage,\s*read>/);
  assert.doesNotMatch(d.vertex + d.fragment, /var<storage,\s*read_write>/);
  assert.equal(bindings.length, 2, 'the source emits separate vertex and fragment binding slots');
  assert.equal(new Set(bindings.map(binding => `${binding.group}/${binding.binding}`)).size, 2);
  assert.ok(bindings.every(binding => binding.attribute === attribute));
  assert.deepEqual(captured.storage, bindings); assert.equal(captured.textures.length, 0);
  assert.ok(Object.isFrozen(bindings) && bindings.every(Object.isFrozen));
  const layouts = bindings.map(({group, binding}) => d.groups[group].entries[binding]);
  assert.deepEqual(new Set(layouts.map(layout => layout.visibility)), new Set([1, 2]));
  for (const layout of layouts) {
    assert.equal(layout.buffer.type, 'read-only-storage'); assert.equal(layout.buffer.minBindingSize, 64);
    assert.notEqual(layout.buffer.hasDynamicOffset, true);
  }
  const old = bindings;
  storage.value = new THREE.StorageBufferAttribute(4, 4);
  assert.equal(f.compile(), d); assert.equal(f.owner.storage(d)[0].attribute, storage.value);
  assert.equal(old[0].attribute, attribute, 'captured attribute identities do not follow a mutable node');
});
test('native storage admits source f32, i32 and u32 vectors with explicit vec3 padding', t => {
  const f = rig(t);
  for (const [ArrayType, prefix, scalar] of [[Float32Array, '', 'float'], [Int32Array, 'i', 'int'], [Uint32Array, 'u', 'uint']]) {
    for (const width of [1, 2, 3, 4]) {
      const stride = width === 3 ? 4 : width, attribute = new THREE.StorageBufferAttribute(2, stride, ArrayType);
      attribute.array.fill(ArrayType === Int32Array ? -19 : 29);
      const storage = N.storage(attribute, width === 1 ? scalar : `${prefix}vec${width}`, 2);
      f.material.fragmentNode = N.vec4(storage.element(0));
      const d = f.compile(), captured = f.owner.captureDraw(d, f.context).storage;
      assert.equal(captured.length, 1); assert.equal(captured[0].attribute, attribute);
      assert.equal(captured[0].attribute.array.constructor, ArrayType);
      const binding = d.groups[captured[0].group].entries[captured[0].binding];
      assert.equal(binding.buffer.minBindingSize, 2 * stride * 4);
      assert.match(d.fragment, new RegExp(`(?:array<\\s*|vec${width}<\\s*)${ArrayType === Float32Array ? 'f32' : ArrayType === Int32Array ? 'i32' : 'u32'}`));
    }
  }
  const packed = new THREE.StorageBufferAttribute(2, 3);
  f.material.fragmentNode = N.vec4(N.storage(packed, 'vec3', 2).element(0), 1);
  const packedProgram = f.compile();
  assert.equal(f.owner.storage(packedProgram)[0].attribute, packed);
  assert.equal(packed.itemSize, 3, 'graphics does not normalize or upload the compute attribute');
});
test('storage alias, count and layout changes invalidate programs before captured use', t => {
  const f = rig(t), a = new THREE.StorageBufferAttribute(4, 4), b = new THREE.StorageBufferAttribute(4, 4);
  const left = N.storage(a, 'vec4'), right = N.storage(a, 'vec4');
  f.material.fragmentNode = left.element(0).add(right.element(1));
  const aliased = f.compile(); assert.equal(f.owner.storage(aliased).length, 1);
  right.value = b;
  assert.throws(() => f.owner.captureDraw(aliased, f.context), {code: 'THREE_NODE_PROGRAM_CHANGED'});
  const split = f.compile(); assert.notEqual(split, aliased); assert.equal(f.owner.storage(split).length, 2);
  right.bufferCount = 2;
  const bounded = f.compile(); assert.notEqual(bounded, split);
  const bigger = new THREE.StorageBufferAttribute(8, 4); right.value = bigger;
  assert.throws(() => f.owner.captureDraw(bounded, f.context), {code: 'THREE_NODE_PROGRAM_CHANGED'});
  assert.notEqual(f.compile(), bounded);
  right.value = new THREE.StorageBufferAttribute(8, 4, Uint32Array);
  assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_STORAGE'});
});
test('storage changed by an object update is captured only when its compiled shape still matches', t => {
  const f = rig(t), initial = new THREE.StorageBufferAttribute(4, 4), next = new THREE.StorageBufferAttribute(4, 4),
    storage = N.storage(initial, 'vec4', 4); let replacement = next, updates = 0;
  const gain = N.uniform(1).onObjectUpdate(() => { updates++; storage.value = replacement; return 1; });
  f.material.fragmentNode = storage.element(0).mul(gain);
  const d = f.compile(); assert.equal(updates, 0);
  assert.equal(f.owner.captureDraw(d, f.context).storage[0].attribute, next); assert.equal(updates, 1);
  replacement = new THREE.StorageBufferAttribute(8, 4);
  assert.throws(() => f.owner.captureDraw(d, {...f.context, renderId: 2}), {code: 'THREE_NODE_PROGRAM_CHANGED'});
  assert.equal(updates, 2);
});
test('compatible vector and struct replacements between updates retain the program and each captured identity', t => {
  for (const type of ['vec4', N.struct({color: 'vec4'}, 'ReplacementRecord')]) {
    const f = rig(t), a = new THREE.StorageBufferAttribute(4, 4), b = new THREE.StorageBufferAttribute(4, 4),
      after = new THREE.StorageBufferAttribute(4, 4), storage = N.storage(a, type, 4);
    let updates = 0;
    const gain = N.uniform(1).onObjectUpdate(() => { storage.value = ++updates === 1 ? a : b; return 1; });
    gain.updateAfterType = 'object'; gain.updateAfter = () => { storage.value = after; };
    f.material.fragmentNode = (type === 'vec4' ? storage.element(0) : storage.element(0).get('color')).mul(gain);
    const d = f.compile(), first = f.owner.captureDraw(d, f.context);
    f.owner.after(d, f.context); assert.equal(storage.value, after);
    assert.equal(f.compile(), d, 'after-update replacement preserves the source binding layout');
    const second = f.owner.captureDraw(d, {...f.context, renderId: 2});
    assert.equal(updates, 2); assert.equal(first.storage[0].attribute, a); assert.equal(second.storage[0].attribute, b);
  }
});
test('fixed storage bindings stay independent when replacements change their aliases with unsized nodes', t => {
  const f = rig(t), a = new THREE.StorageBufferAttribute(4, 4), b = new THREE.StorageBufferAttribute(4, 4);
  const left = N.storage(a, 'vec4', 4), right = N.storage(a, 'vec4', 4), unsized = N.storage(a, 'vec4');
  f.material.fragmentNode = left.element(0).add(right.element(1)).add(unsized.element(2));
  const d = f.compile(); assert.equal(f.owner.storage(d).length, 3);
  left.value = b;
  assert.equal(f.compile(), d); assert.deepEqual(f.owner.storage(d).map(binding => binding.attribute), [b, a, a]);
  right.value = unsized.value = b;
  assert.equal(f.compile(), d); assert.ok(f.owner.storage(d).every(binding => binding.attribute === b));
});
test('storage aliases created inside Fn invalidate on splitting and merging', t => {
  const f = rig(t), a = new THREE.StorageBufferAttribute(4, 4), b = new THREE.StorageBufferAttribute(4, 4), nodes = {};
  f.material.fragmentNode = N.Fn(() => {
    nodes.left ??= N.storage(a, 'vec4'); nodes.right ??= N.storage(a, 'vec4');
    return nodes.left.element(0).add(nodes.right.element(1));
  })();
  const aliased = f.compile(); assert.equal(f.owner.storage(aliased).length, 1);
  nodes.right.value = b;
  assert.throws(() => f.owner.captureDraw(aliased, f.context), {code: 'THREE_NODE_PROGRAM_CHANGED'});
  const split = f.compile(); assert.equal(f.owner.storage(split).length, 2);
  assert.deepEqual(new Set(f.owner.captureDraw(split, f.context).storage.map(value => value.attribute)), new Set([a, b]));
  nodes.right.value = a;
  assert.throws(() => f.owner.captureDraw(split, f.context), {code: 'THREE_NODE_PROGRAM_CHANGED'});
  const merged = f.compile(); assert.equal(f.owner.storage(merged).length, 1);
  nodes.left.value = nodes.right.value = b;
  assert.equal(f.compile(), merged); assert.equal(f.owner.captureDraw(merged, f.context).storage[0].attribute, b);
});
test('graphics storage assignments fail before a descriptor is published, including Fn and component targets', t => {
  const f = rig(t), storage = N.storage(new THREE.StorageBufferAttribute(4, 4), 'vec4', 4);
  for (const [target, value] of [[storage.element(0), N.vec4(1)], [storage.element(0).xy, N.vec2(1)],
    [storage.element(0).element(1), N.float(1)], [storage.element(0).context({}), N.vec4(1)]]) {
    f.material.fragmentNode = N.Fn(() => { target.assign(value); return N.vec4(1); })();
    assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_STORAGE'});
    assert.equal(f.owner.diagnostics.programs, 0);
  }
  f.material.fragmentNode = N.Fn(() => {
    const local = storage.element(0).toVar(); local.x.assign(.5); return local;
  })();
  assert.equal(f.owner.storage(f.compile())[0].attribute, storage.value, 'writes to a local copy remain valid');
});
for (const Material of [THREE.MeshBasicNodeMaterial, THREE.MeshStandardNodeMaterial]) {
  test(`${Material.name} storage instancing retains source matrix, normal, color and authored instance-index reads`, t => {
    const f = instanceRig(t, Material, 3), extra = new THREE.StorageBufferAttribute(4, 4);
    f.material.colorNode = f.tint.mul(N.storage(extra, 'vec4', 4).element(N.instanceIndex).xyz);
    const d = f.compile(), draw = f.owner.captureDraw(d, f.context);
    assert.equal(d.instanceCapacity, 3);
    assert.match(d.vertex, /@builtin\( instance_index \)/);
    assert.match(d.vertex, /array< mat4x4<f32> >/);
    assert.match(d.vertex, /normalLocal = normalize\(.*transpose\( tsl_inverse_mat3/);
    assert.match(d.vertex, /varyings\.vInstanceColor = .*\[ instanceIndex \]/);
    assert.match(d.fragment, /vInstanceColor/); assert.match(d.fragment, /var<storage, read>/);
    assert.ok(d.vertex.indexOf('positionLocal = ( NodeBuffer_') < d.vertex.indexOf('positionLocal = ( positionLocal +'),
      'the source applies instance transforms before authored positionNode');
    assert.ok(d.attributes.every(attribute => f.object.geometry.attributes[attribute.name]), 'instance data adds no vertex streams');
    for (const [attribute, bytes] of [[f.object.instanceMatrix, 256], [f.object.instanceColor, 48], [extra, 64]]) {
      const binding = draw.storage.find(value => value.attribute === attribute); assert.ok(binding);
      assert.equal(d.groups[binding.group].entries[binding.binding].buffer.minBindingSize, bytes);
    }
    assert.equal(f.object.instanceColor.itemSize, 3, 'graphics does not normalize or upload source storage');
  });
}
for (const Material of [THREE.MeshBasicNodeMaterial, THREE.MeshLambertNodeMaterial]) {
  test(`${Material.name} CPU instances retain source matrix uniforms, normals and captured RGB streams`, t => {
    const f = cpuInstanceRig(t, {Material}), d = f.compile(), view = f.owner.geometry(d);
    const generated = d.attributes.filter(attribute => !f.object.geometry.attributes[attribute.name]);
    assert.equal(d.instanceCapacity, 3); assert.equal(generated.length, 1);
    assert.match(d.vertex, /array< mat4x4<f32>, 4 >/); assert.match(d.vertex, /@builtin\( instance_index \)/);
    assert.match(d.vertex, /normalLocal = normalize\(.*transpose\( tsl_inverse_mat3/);
    assert.match(d.vertex, /varyings\.vInstanceColor = /); assert.match(d.fragment, /vInstanceColor/);
    assert.equal(view.geometry, f.object.geometry); assert.equal(view.attributes.position, f.object.geometry.attributes.position);
    assert.equal(f.owner.attributeBytes(d), 36);
    const draw = f.owner.captureDraw(d, f.context); assert.equal(draw.storage.length, 0); assert.equal(draw.attributes.bytes, 36);
    f.object.instanceColor.array.fill(.875); draw.attributes.install();
    const privateColor = view.attributes[generated[0].name];
    assert.equal(privateColor.isInstancedBufferAttribute, true); assert.notEqual(privateColor, f.object.instanceColor);
    assert.notEqual(privateColor.array, f.object.instanceColor.array); assert.deepEqual(Array.from(privateColor.array), Array(9).fill(.5));
    assert.equal(f.compile(), d, 'unmarked CPU value edits are data, not graph structure');
    f.object.count = 0; assert.equal(f.compile(), d);
  });
}
test('large CPU instance matrices use four source columns sharing one captured interleaved owner', t => {
  const f = cpuInstanceRig(t, {count: 5, uniformLimit: 256}), d = f.compile(), view = f.owner.geometry(d);
  const generated = d.attributes.filter(attribute => !f.object.geometry.attributes[attribute.name]);
  const columns = generated.filter(attribute => attribute.components === 4).map(attribute => view.attributes[attribute.name]);
  assert.equal(generated.length, 5); assert.equal(columns.length, 4); assert.equal(new Set(columns.map(attribute => attribute.data)).size, 1);
  assert.deepEqual(columns.map(attribute => attribute.offset), [0, 4, 8, 12]);
  assert.equal(columns[0].data.stride, 16); assert.equal(columns[0].data.isInstancedInterleavedBuffer, true);
  assert.doesNotMatch(d.vertex, /array< mat4x4<f32>, 5 >/); assert.equal(d.instanceCapacity, 3);
  assert.equal(f.owner.attributeBytes(d), 5 * 64 + 36);
  const first = f.owner.captureDraw(d, f.context), saved = f.object.instanceMatrix.array.slice();
  f.object.instanceMatrix.array.fill(7); f.object.instanceMatrix.needsUpdate = true;
  const second = f.owner.captureDraw(d, {...f.context, frameId: 2, renderId: 2});
  first.attributes.install(); assert.deepEqual(columns[0].data.array, saved);
  second.attributes.install(); assert.deepEqual(Array.from(columns[0].data.array), Array(80).fill(7));
  assert.notEqual(columns[0].data.array, f.object.instanceMatrix.array);
  assert.deepEqual(Array.from(f.object.instanceMatrix.array), Array(80).fill(7), 'install never rewrites the public source');
});
test('ordinary and storage-backed instance matrices and colors can be mixed without extra owners', t => {
  const f = cpuInstanceRig(t), cpuMatrix = f.object.instanceMatrix;
  f.object.instanceColor = new THREE.StorageInstancedBufferAttribute(3, 4);
  const uniform = f.compile(), first = f.owner.captureDraw(uniform, f.context);
  assert.equal(f.owner.attributeBytes(uniform), 0); assert.equal(first.attributes, null); assert.equal(f.owner.geometry(uniform), f.object.geometry);
  assert.match(uniform.vertex, /array< mat4x4<f32>, 4 >/); assert.equal(first.storage[0].attribute, f.object.instanceColor);
  f.object.instanceMatrix = new THREE.StorageInstancedBufferAttribute(cpuMatrix.array, 16);
  f.object.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(9), 3);
  const storage = f.compile(), second = f.owner.captureDraw(storage, {...f.context, frameId: 2, renderId: 2});
  assert.equal(second.storage.length, 1); assert.equal(second.storage[0].attribute, f.object.instanceMatrix);
  assert.equal(second.attributes.bytes, 36); assert.equal(storage.instanceCapacity, 3);
  f.object.instanceMatrix = cpuMatrix; f.object.instanceColor = null;
  const plain = f.compile(); assert.equal(plain.instanceCapacity, 4); assert.equal(f.owner.attributeBytes(plain), 0);
  assert.equal(f.owner.captureDraw(plain, {...f.context, frameId: 3, renderId: 3}).attributes, null);
});
test('generated attributes capture after before-updates and before current node updates', t => {
  const f = rig(t), color = N.bufferAttribute(new Float32Array(12).fill(.25), 'vec3'), gain = N.uniform(1);
  let source, before = 0, current = 0;
  gain.updateBeforeType = 'object'; gain.updateBefore = () => { before++; source.array.fill(.5); source.needsUpdate = true; };
  gain.updateType = 'object'; gain.update = () => { current++; source.array.fill(.75); source.needsUpdate = true; };
  f.material.colorNode = color.mul(gain);
  const d = f.compile(), view = f.owner.geometry(d), name = d.attributes.find(attribute => !f.object.geometry.attributes[attribute.name]).name;
  source = color.attribute.data;
  const draw = f.owner.captureDraw(d, f.context); draw.attributes.install();
  assert.equal(before, 1); assert.equal(current, 1);
  assert.deepEqual(Array.from(view.attributes[name].data.array), Array(12).fill(.5));
  assert.deepEqual(Array.from(source.array), Array(12).fill(.75));
  assert.match(d.vertex, new RegExp(`@location\\( ${d.attributes.find(attribute => attribute.name === name).location} \\) ${name} : vec3<f32>`));
});
test('public direct attribute nodes share ordinary geometry upload histories', t => {
  for (const deferred of [false, true]) {
    const f = rig(t), source = new THREE.Float32BufferAttribute(new Float32Array(12).fill(.25), 3), gain = N.uniform(1);
    let updates = 0; gain.updateBeforeType = 'object'; gain.updateBefore = () => { updates++; };
    gain.updateType = 'object'; gain.update = () => { updates++; };
    f.object.geometry.setAttribute('color', source); f.material.vertexColors = true;
    const graph = () => N.bufferAttribute(source).mul(gain);
    f.material.colorNode = deferred ? N.Fn(graph)() : graph();
    source.addUpdateRange(0, 3); source.needsUpdate = true;
    const descriptor = f.compile(), sourceBuilder = new THREE.WGSLNodeBuilder(f.object, f.renderer);
    sourceBuilder.scene = f.scene; sourceBuilder.camera = f.camera; sourceBuilder.build();
    assert.equal(descriptor.vertex, sourceBuilder.vertexShader); assert.equal(descriptor.fragment, sourceBuilder.fragmentShader);
    assert.equal(updates, 0); assert.equal(f.owner.diagnostics.programs, 1);
    assert.deepEqual(source.updateRanges, [{start: 0, count: 3}]);
    assert.deepEqual(Array.from(source.array), Array(12).fill(.25));
    assert.throws(() => f.owner.captureDraw(descriptor, f.context), {code: 'THREE_NODE_PROGRAM_ATTRIBUTE'},
      'standalone draw capture must supply the same geometry owner as ordinary inputs');
    assert.equal(updates, 0);
    const histories = createThreeNodeBundles(THREE); t.after(() => histories.dispose());
    const capture = renderId => {
      const packet = f.owner.captureDraw(descriptor, {...f.context, renderId,
        captureGeometry: (view, attributes, inputs) => histories.captureGeometry(view, attributes, renderId, inputs)});
      t.after(() => packet.bundleGeometry.release()); return packet.bundleGeometry.geometry;
    };
    const name = descriptor.attributes.find(input => input.name !== 'color' && f.owner.geometry(descriptor).attributes[input.name] === source).name;
    assert.equal(f.owner.geometry(descriptor).attributes[name], source);
    assert.equal(f.owner.attributeBytes(descriptor), 0, 'the generated owner does not duplicate shared CPU history');
    const first = capture(1);
    assert.equal(first.attributes.color, first.attributes[name], 'ordinary and authored bindings share one captured owner');
    assert.deepEqual(source.updateRanges, [{start: 0, count: 3}], 'source first allocation retains ranges');
    source.array.fill(.875); source.array.fill(.5, 0, 3); source.needsUpdate = true;
    const second = capture(2);
    assert.deepEqual([...second.attributes[name].array], [...Array(3).fill(.5), ...Array(9).fill(.25)]);
    assert.deepEqual(source.updateRanges, []);
    source.array = new Float32Array(12);
    assert.equal(f.compile(), descriptor, 'same-layout public array replacement does not replace the source shader');
    assert.deepEqual([...capture(3).attributes[name].array], [...second.attributes[name].array], 'unmarked CPU edits remain stale');
    assert.deepEqual([...first.attributes[name].array], Array(12).fill(.25), 'accepted geometry remains immutable');
    assert.equal(updates, 6);
  }
});
test('public interleaved attribute nodes share position/color owners and partial ranges', t => {
  for (const deferred of [false, true]) {
    const f = rig(t), source = new THREE.InterleavedBuffer(new Float32Array(24).fill(.25), 6), gain = N.uniform(1);
    const position = new THREE.InterleavedBufferAttribute(source, 3, 0), color = new THREE.InterleavedBufferAttribute(source, 3, 3);
    let updates = 0; gain.updateBeforeType = 'object'; gain.updateBefore = () => { updates++; };
    gain.updateType = 'object'; gain.update = () => { updates++; };
    f.object.geometry.setAttribute('position', position); f.object.geometry.setAttribute('color', color);
    f.material.vertexColors = true;
    const graph = () => N.bufferAttribute(source, 'vec3', 6, 3).mul(gain);
    f.material.colorNode = deferred ? N.Fn(graph)() : graph();
    source.addUpdateRange(3, 3); source.needsUpdate = true;
    const descriptor = f.compile(), sourceBuilder = new THREE.WGSLNodeBuilder(f.object, f.renderer);
    sourceBuilder.scene = f.scene; sourceBuilder.camera = f.camera; sourceBuilder.build();
    assert.equal(descriptor.vertex, sourceBuilder.vertexShader); assert.equal(descriptor.fragment, sourceBuilder.fragmentShader);
    assert.equal(updates, 0); assert.equal(f.owner.diagnostics.programs, 1);
    assert.deepEqual(source.updateRanges, [{start: 3, count: 3}]);
    assert.deepEqual(Array.from(source.array), Array(24).fill(.25));
    assert.equal(f.object.geometry.attributes.position, position); assert.equal(f.object.geometry.attributes.color, color);
    const histories = createThreeNodeBundles(THREE); t.after(() => histories.dispose());
    const capture = renderId => {
      const packet = f.owner.captureDraw(descriptor, {...f.context, renderId,
        captureGeometry: (view, attributes, inputs) => histories.captureGeometry(view, attributes, renderId, inputs)});
      t.after(() => packet.bundleGeometry.release()); return packet.bundleGeometry.geometry;
    };
    const name = descriptor.attributes.find(input => !['position', 'color'].includes(input.name)).name;
    const first = capture(1);
    assert.equal(first.attributes.position.data, first.attributes[name].data);
    assert.equal(first.attributes.color.data, first.attributes[name].data);
    assert.equal(first.attributes[name].offset, 3);
    source.array.fill(.875); source.array.fill(.5, 3, 6); source.needsUpdate = true;
    const second = capture(2), expected = Array(24).fill(.25); expected.fill(.5, 3, 6);
    assert.deepEqual([...second.attributes[name].data.array], expected);
    assert.deepEqual(source.updateRanges, []);
    assert.deepEqual([...first.attributes[name].data.array], Array(24).fill(.25));
    assert.equal(updates, 4);
  }
});
test('small CPU matrix uniforms see current updates while RGB attributes keep the preceding geometry upload', t => {
  const f = cpuInstanceRig(t); let calls = 0;
  f.material.opacityNode = N.uniform(1).onObjectUpdate(() => {
    calls++; f.object.instanceMatrix.array[12] = calls / 4;
    f.object.instanceColor.array.fill(calls / 4); f.object.instanceColor.needsUpdate = true; return 1;
  });
  const d = f.compile(), view = f.owner.geometry(d), color = d.attributes.find(attribute => !f.object.geometry.attributes[attribute.name]);
  const first = f.owner.captureDraw(d, f.context); first.attributes.install();
  assert.deepEqual(Array.from(view.attributes[color.name].array), Array(9).fill(.5));
  assert.ok(floats(first.uniforms).includes(.25));
  const second = f.owner.captureDraw(d, {...f.context, frameId: 2, renderId: 2}); second.attributes.install();
  assert.deepEqual(Array.from(view.attributes[color.name].array), Array(9).fill(.25));
  assert.ok(floats(second.uniforms).includes(.5)); assert.equal(calls, 2);
});
test('CPU instance replacements rebuild source closures while existing captured streams remain usable', t => {
  const f = cpuInstanceRig(t), d = f.compile(), oldView = f.owner.geometry(d), first = f.owner.captureDraw(d, f.context);
  const name = d.attributes.find(attribute => !f.object.geometry.attributes[attribute.name]).name;
  f.object.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(6).fill(.75), 3);
  assert.throws(() => f.owner.captureDraw(d, f.context), {code: 'THREE_NODE_PROGRAM_CHANGED'});
  const next = f.compile(); assert.notEqual(next, d); assert.equal(next.instanceCapacity, 2);
  const second = f.owner.captureDraw(next, {...f.context, frameId: 2, renderId: 2});
  second.attributes.install(); first.attributes.install();
  assert.deepEqual(Array.from(oldView.attributes[name].array), Array(9).fill(.5));
  f.object.instanceMatrix.array = f.object.instanceMatrix.array.slice();
  assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_CHANGED'});
  assert.throws(() => f.owner.captureDraw(next, f.context), {code: 'THREE_NODE_PROGRAM_CHANGED'});
  f.object.instanceMatrix = new THREE.InstancedBufferAttribute(f.object.instanceMatrix.array, 16);
  assert.notEqual(f.compile(), next, 'replacing the source attribute builds a fresh matrix closure');
  f.object.instanceColor.array = f.object.instanceColor.array.slice();
  assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_CHANGED'});
});
test('generated Float32 nodes retain private history across recompiles and reject stale input aliases', t => {
  const f = rig(t), array = new Float32Array(12).fill(.25), color = N.bufferAttribute(array, 'vec3');
  f.material.colorNode = color;
  const d = f.compile(), first = f.owner.captureDraw(d, f.context), view = f.owner.geometry(d);
  const name = d.attributes.find(attribute => !f.object.geometry.attributes[attribute.name]).name;
  first.attributes.install(); array.fill(.875); f.material.opacityNode = N.uniform(.75);
  const changed = f.compile(), second = f.owner.captureDraw(changed, {...f.context, renderId: 2}); second.attributes.install();
  const nextName = changed.attributes.find(attribute => !f.object.geometry.attributes[attribute.name]).name;
  const nextAttribute = f.owner.geometry(changed).attributes[nextName];
  assert.deepEqual(Array.from(nextAttribute.data.array), Array(12).fill(.25), 'source upload history survives shader replacement');
  first.attributes.install(); assert.deepEqual(Array.from(view.attributes[name].data.array), Array(12).fill(.25));
  color.value = new Float32Array(12);
  assert.throws(() => f.owner.captureDraw(changed, f.context), {code: 'THREE_NODE_PROGRAM_CHANGED'});
  assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_CHANGED'});
  f.material.colorNode = N.bufferAttribute(color.value, 'vec3'); assert.doesNotThrow(f.compile);
});
for (const [Type, scalar, prefix, word] of [[Uint32Array, 'uint', 'u', 0xf0000001], [Int32Array, 'int', 'i', -0x70000001]])
for (const width of [1, 2, 3, 4]) for (const instanced of [false, true])
test(`generated ${scalar} width ${width} instanced flag=${instanced} preserves source WGSL, layouts and exact integer bytes`, t => {
  const f = rig(t), stride = width + 2, array = new Type(4 * stride).fill(word);
  const type = width === 1 ? scalar : `${prefix}vec${width}`;
  // r186's scalar/vector factory omits its instanced argument. Even an explicit
  // setter leaves the plain interleaved owner in source per-vertex step mode.
  const input = (instanced ? N.instancedBufferAttribute : N.bufferAttribute)(array, type, stride, 1).setInstanced(instanced);
  const value = width === 1 ? input : input.x;
  f.material.colorNode = N.vec3(N.float(value.bitAnd(255)).div(255), .25, .5);
  const descriptor = f.compile(), source = new THREE.WGSLNodeBuilder(f.object, f.renderer);
  source.scene = f.scene; source.camera = f.camera; source.build();
  assert.equal(descriptor.vertex, source.vertexShader); assert.equal(descriptor.fragment, source.fragmentShader);
  const reflected = descriptor.attributes.find(attribute => !f.object.geometry.attributes[attribute.name]);
  assert.equal(reflected.scalar, scalar); assert.equal(reflected.components, width);
  const view = f.owner.geometry(descriptor), generated = view.attributes[reflected.name];
  const first = f.owner.captureDraw(descriptor, f.context);
  first.attributes.install();
  assert.equal(generated.data.array.constructor, Type); assert.equal(generated.data.array[1], word);
  assert.equal(generated.data.stride, stride); assert.equal(generated.offset, 1);
  assert.equal(generated.data.isInstancedInterleavedBuffer === true, false);
  assert.notEqual(generated.data, input.attribute.data); assert.equal(input.attribute.data.array, array);
  assert.match(descriptor.fragment, /@interpolate\(flat, either\)/);
  const device = geometryDevice(), gpu = createGpuProgramGeometry(device, view, descriptor.attributes, {attributeTypes: 'webgpu'});
  t.after(() => gpu.dispose());
  const snapshot = programGeometrySnapshot(gpu, device);
  const expected = new SourceWebGPUAttributeUtils(null).createShaderVertexBuffers({getAttributes: () =>
    descriptor.attributes.map(attribute => attribute.name === reflected.name ? input.attribute : f.object.geometry.attributes[attribute.name])});
  assert.deepEqual(snapshot.layouts, expected);
  const slot = snapshot.layouts.findIndex(layout => layout.attributes.some(attribute => attribute.shaderLocation === reflected.location));
  assert.deepEqual([...new Type(snapshot.vertexBuffers[slot].data)], [...array]);
});
for (const [Type, scalar, word] of [[Uint8Array, 'uint', 233], [Uint16Array, 'uint', 65003],
  [Int8Array, 'int', -119], [Int16Array, 'int', -32003]])
for (const inputKind of ['separate', 'interleaved', 'raw'])
test(`${Type.name} ${inputKind} node attributes retain source integer WGSL and exact uploaded components`, t => {
  const f = rig(t), width = inputKind === 'separate' ? 1 : 3, stride = inputKind === 'separate' ? 1 : 4;
  const array = new Type(Array.from({length: 4 * stride}, (_, index) => word + index));
  const attribute = inputKind === 'separate' ? new THREE.BufferAttribute(array, width) : null;
  const value = inputKind === 'interleaved' ? new THREE.InterleavedBuffer(array, stride) : attribute ?? array;
  const input = inputKind === 'separate' ? N.bufferAttribute(value)
    : N.bufferAttribute(value, `${scalar === 'uint' ? 'u' : 'i'}vec3`, stride);
  f.material.colorNode = N.vec3(input);
  const descriptor = f.compile(), source = new THREE.WGSLNodeBuilder(f.object, f.renderer);
  source.scene = f.scene; source.camera = f.camera; source.build();
  assert.equal(descriptor.vertex, source.vertexShader); assert.equal(descriptor.fragment, source.fragmentShader);
  const reflected = descriptor.attributes.find(item => item.name.startsWith('nodeAttribute'));
  assert.equal(reflected.scalar, scalar); assert.equal(reflected.components, width);
  assert.equal(inputKind === 'separate' ? attribute.array : value.array ?? value, array,
    'shader construction cannot perform the first source upload');
  const histories = createThreeNodeBundles(THREE); t.after(() => histories.dispose());
  const view = f.owner.geometry(descriptor), draw = f.owner.captureDraw(descriptor, {...f.context,
    captureGeometry: (view, attributes, inputs) => histories.captureGeometry(view, attributes, 1, inputs)});
  draw.attributes?.install(); t.after(() => draw.bundleGeometry?.release());
  const device = geometryDevice(), gpu = createGpuProgramGeometry(device, draw.bundleGeometry?.geometry ?? view,
    descriptor.attributes, {attributeTypes: 'webgpu'});
  t.after(() => gpu.dispose());
  const snapshot = programGeometrySnapshot(gpu, device), slot = snapshot.layouts.findIndex(layout =>
    layout.attributes.some(item => item.shaderLocation === reflected.location));
  const layout = snapshot.layouts[slot], selected = layout.attributes.find(item => item.shaderLocation === reflected.location);
  const Words = scalar === 'uint' ? Uint32Array : Int32Array;
  const uploaded = new Words(snapshot.vertexBuffers[slot].data), actual = [];
  for (let vertex = 0; vertex < 4; vertex++) for (let component = 0; component < width; component++)
    actual.push(uploaded[(vertex * layout.arrayStride + selected.offset) / 4 + component]);
  assert.deepEqual(actual, Array.from({length: 4}, (_, vertex) =>
    [...array.subarray(vertex * stride, vertex * stride + width)]).flat());
  assert.equal(inputKind === 'separate' ? view.attributes[reflected.name] : input.attribute.data.array, inputKind === 'separate' ? attribute : array);
});

for (const [Type, scalar] of [[Uint8Array, 'uint'], [Uint16Array, 'uint'], [Int8Array, 'int'], [Int16Array, 'int']])
test(`${Type.name} named inputs remain available to inherited node-material construction`, t => {
  const f = rig(t), values = new Type([1, 2, 3, 4]);
  f.object.geometry.setAttribute('selection', new THREE.BufferAttribute(values, 1));
  class SelectionMaterial extends THREE.MeshBasicNodeMaterial {
    setupDiffuseColor(builder) {
      super.setupDiffuseColor(builder);
      N.diffuseColor.rgb.assign(N.vec3(N.attribute('selection')));
    }
  }
  const material = new SelectionMaterial(); f.object.material = material;
  const context = {...f.context, material};
  const descriptor = f.owner.compile(material, f.object, context), source = new THREE.WGSLNodeBuilder(f.object, f.renderer);
  source.scene = f.scene; source.camera = f.camera; source.build();
  assert.equal(descriptor.vertex, source.vertexShader); assert.equal(descriptor.fragment, source.fragmentShader);
  assert.equal(descriptor.attributes.find(attribute => attribute.name === 'selection').scalar, scalar);
  assert.equal(f.owner.geometry(descriptor).attributes.selection, f.object.geometry.attributes.selection);
  assert.equal(f.owner.compile(material, f.object, context), descriptor);
});

test('narrow integer node streams reject mismatched scalar and source-invalid interleaved layouts before callbacks', t => {
  for (const [Type, type, width, stride, offset] of [
    [Uint8Array, 'ivec4', 4, 4, 0], [Int16Array, 'uvec2', 2, 2, 0],
    [Uint16Array, 'vec2', 2, 2, 0], [Uint8Array, 'uint', 1, 4, 0],
    [Int16Array, 'ivec3', 3, 3, 0], [Uint8Array, 'uvec2', 2, 4, 1],
  ]) {
    const f = rig(t); let updates = 0;
    const array = new Type(stride * 4), owner = new THREE.InterleavedBuffer(array, stride);
    const input = N.bufferAttribute(owner, type, stride, offset);
    f.material.colorNode = N.vec3(input).mul(N.uniform(1).onObjectUpdate(() => { updates++; return 1; }));
    assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_ATTRIBUTE'}, `${Type.name}/${type}/${width}`);
    assert.equal(updates, 0); assert.equal(f.owner.diagnostics.programs, 0);
  }
});

test('generated integer stream scalar mismatches refuse before callbacks', t => {
  for (const [Type, type] of [[Uint32Array, 'vec3'], [Int32Array, 'uvec3'], [Uint32Array, 'ivec3'], [Float32Array, 'ivec3']]) {
    const f = rig(t); let calls = 0;
    const input = N.bufferAttribute(new Type(12), type);
    f.material.colorNode = N.vec3(input).mul(N.uniform(1).onObjectUpdate(() => { calls++; return 1; }));
    assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_ATTRIBUTE'}); assert.equal(calls, 0);
    assert.equal(f.owner.diagnostics.programs, 0);
  }
});
test('native generated, instance and storage bindings ignore WebGL upload callbacks without rebuilding programs', t => {
  const inert = attribute => Object.defineProperty(attribute, 'onUploadCallback', {
    configurable: true, get() { assert.fail('native binding must not read onUploadCallback'); },
  });
  const f = rig(t), color = N.bufferAttribute(new Float32Array(12).fill(.25), 'vec3');
  f.material.colorNode = color;
  const generated = f.compile(); inert(color.attribute.data);
  assert.equal(f.compile(), generated); f.owner.captureDraw(generated, f.context).attributes.install();
  for (const fixture of [cpuInstanceRig(t), cpuInstanceRig(t, {count: 5, uniformLimit: 256}), instanceRig(t)]) {
    const descriptor = fixture.compile(); inert(fixture.object.instanceMatrix); inert(fixture.object.instanceColor);
    assert.equal(fixture.compile(), descriptor);
    fixture.owner.captureDraw(descriptor, fixture.context).attributes?.install();
  }
  const storage = new THREE.StorageBufferAttribute(4, 4); inert(storage);
  f.material.colorNode = N.storage(storage, 'vec4', 4).element(0).xyz;
  const descriptor = f.compile(), draw = f.owner.captureDraw(descriptor, {...f.context, renderId: 2});
  assert.ok(draw.storage.every(binding => binding.attribute === storage));
  assert.equal(f.compile(), descriptor);
});
test('generated attribute shape and range guards run before, between and after source callbacks', t => {
  for (const boundary of ['before', 'current', 'preflight']) {
    const f = rig(t), color = N.bufferAttribute(new Float32Array(12), 'vec3');
    const gain = N.uniform(1); let before = 0, current = 0;
    gain.updateBeforeType = 'object'; gain.updateBefore = () => { before++; if (boundary === 'before') color.attribute.itemSize = 2; };
    gain.updateType = 'object'; gain.update = () => { current++; if (boundary === 'current') color.attribute.itemSize = 2; };
    f.material.colorNode = color.mul(gain); const d = f.compile();
    if (boundary === 'preflight') color.attribute.itemSize = 2;
    assert.throws(() => f.owner.captureDraw(d, f.context), {code: 'THREE_NODE_PROGRAM_CHANGED'});
    assert.equal(before, boundary === 'preflight' ? 0 : 1); assert.equal(current, boundary === 'current' ? 1 : 0);
  }
  const f = rig(t), color = N.bufferAttribute(new Float32Array(12), 'vec3'); let updates = 0;
  f.material.colorNode = color.mul(N.uniform(1).onObjectUpdate(() => { updates++; return 1; }));
  const d = f.compile(); color.attribute.data.addUpdateRange(11, 2);
  assert.throws(() => f.owner.captureDraw(d, f.context), {code: 'THREE_NODE_PROGRAM_ATTRIBUTE'}); assert.equal(updates, 0);
});
test('generated streams reject unsupported data before node callbacks', t => {
  for (const source of [new Uint32Array(12), new Float32Array(new SharedArrayBuffer(48)),
    new Float32Array(new ArrayBuffer(48, {maxByteLength: 96}))]) {
    const f = rig(t); let updates = 0;
    f.material.colorNode = N.bufferAttribute(source, 'vec3').mul(N.uniform(1).onObjectUpdate(() => { updates++; return 1; }));
    assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_ATTRIBUTE'}); assert.equal(updates, 0);
  }
  const f = rig(t), color = N.bufferAttribute(new Float32Array(12), 'vec3'); f.material.colorNode = color;
  f.compile(); color.attribute.normalized = true;
  assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_ATTRIBUTE'});
  color.attribute.normalized = false;
  f.material.fragmentNode = N.Fn(() => { color.assign(N.vec3(1)); return N.vec4(1); })();
  assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_ATTRIBUTE'});
});
test('instance graph keys retain data/count updates but rebuild captured matrix/color identities and capacities', t => {
  const f = instanceRig(t, THREE.MeshBasicNodeMaterial, 3), d = f.compile();
  f.object.instanceMatrix.array[12] = .25; f.object.instanceMatrix.needsUpdate = true;
  f.object.instanceColor.array = new Float32Array(12); f.object.instanceColor.itemSize = 4;
  f.object.instanceColor.needsUpdate = true;
  for (const count of [3, 1, 0, 99, -2]) {
    f.object.count = count; assert.equal(f.compile(), d, 'only post-update scene capture bounds draw counts');
  }
  f.object.instanceMatrix = new THREE.StorageInstancedBufferAttribute(4, 16);
  assert.throws(() => f.owner.captureDraw(d, f.context), {code: 'THREE_NODE_PROGRAM_CHANGED'});
  const matrix = f.compile(); assert.notEqual(matrix, d); assert.equal(matrix.instanceCapacity, 3);
  f.object.instanceColor = new THREE.StorageInstancedBufferAttribute(2, 4);
  assert.throws(() => f.owner.captureDraw(matrix, f.context), {code: 'THREE_NODE_PROGRAM_CHANGED'});
  const color = f.compile(); assert.notEqual(color, matrix); assert.equal(color.instanceCapacity, 2);
  f.object.instanceColor = null;
  const plain = f.compile(); assert.equal(plain.instanceCapacity, 4); assert.doesNotMatch(plain.fragment, /vInstanceColor/);
  assert.equal(f.owner.captureDraw(plain, f.context).storage.length, 1);
  f.object.instanceMatrix.array = new Float32Array(32); f.object.instanceMatrix.count = 2;
  const smaller = f.compile(); assert.notEqual(smaller, plain); assert.equal(smaller.instanceCapacity, 2);
  assert.equal(rig(t).compile().instanceCapacity, undefined);
});
test('instance replacements during source updates fail before stale generated bindings can be captured', t => {
  const f = instanceRig(t); let updates = 0, replace = false;
  f.material.colorNode = N.uniform(new THREE.Color()).onObjectUpdate(() => {
    updates++;
    if (replace) f.object.instanceMatrix = new THREE.StorageInstancedBufferAttribute(4, 16);
  });
  const d = f.compile(); f.object.instanceColor = new THREE.StorageInstancedBufferAttribute(3, 4);
  assert.throws(() => f.owner.captureDraw(d, f.context), {code: 'THREE_NODE_PROGRAM_CHANGED'}); assert.equal(updates, 0);
  const changed = f.compile(); replace = true;
  assert.throws(() => f.owner.captureDraw(changed, f.context), {code: 'THREE_NODE_PROGRAM_CHANGED'}); assert.equal(updates, 1);
  replace = false;
  const current = f.compile(); assert.ok(f.owner.captureDraw(current, {...f.context, renderId: 2})); assert.equal(updates, 2);
  f.object.morphTexture = new THREE.DataTexture();
  assert.throws(() => f.owner.captureDraw(current, {...f.context, renderId: 3}), {code: 'THREE_NODE_PROGRAM_OBJECT'});
  assert.equal(updates, 2);
});
test('instance admission refuses malformed CPU/storage streams and deformation before node updates', t => {
  for (const [change, code] of [
    [object => { object.instanceMatrix = new THREE.InstancedBufferAttribute(new Float32Array(64), 4); }, 'OBJECT'],
    [object => { object.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(12), 4); }, 'OBJECT'],
    [object => { object.instanceMatrix = new THREE.InstancedBufferAttribute(new Uint32Array(64), 16); }, 'OBJECT'],
    [object => { object.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(9), 3, false, 2); }, 'OBJECT'],
    [object => { object.instanceMatrix = new THREE.StorageInstancedBufferAttribute(4, 4); }, 'STORAGE'],
    [object => { object.instanceMatrix = new THREE.StorageInstancedBufferAttribute(4, 16, Uint32Array); }, 'STORAGE'],
    [object => { object.instanceColor = new THREE.StorageInstancedBufferAttribute(3, 2); }, 'STORAGE'],
    [object => { object.instanceMatrix = new THREE.StorageInstancedBufferAttribute(0, 16); }, 'STORAGE'],
    [object => { object.morphTexture = new THREE.DataTexture(); }, 'OBJECT'],
    [object => { object.isSkinnedMesh = true; }, 'OBJECT'],
    [object => { object.geometry = new THREE.InstancedBufferGeometry(); }, 'OBJECT'],
  ]) {
    const f = instanceRig(t); let updates = 0;
    f.material.colorNode = N.uniform(new THREE.Color()).onObjectUpdate(() => { updates++; }); change(f.object);
    assert.throws(f.compile, {code: `THREE_NODE_PROGRAM_${code}`}); assert.equal(updates, 0);
  }
});
test('nested captures and thrown callbacks restore the exact outer NodeFrame context', t => {
  const f = rig(t), innerMaterial = new THREE.MeshBasicNodeMaterial(), innerObject = new THREE.Mesh(f.object.geometry, innerMaterial);
  innerMaterial.colorNode = N.vec3(.2); const inner = f.owner.compile(innerMaterial, innerObject, f.context);
  const initial = Object.fromEntries(['renderer', 'scene', 'camera', 'object', 'material', 'compute', 'frameId', 'renderId', 'time', 'deltaTime'].map(k => [k, f.frame[k]]));
  const failure = Error('callback failure'); let nested = false;
  f.material.colorNode = N.uniform(0).onObjectUpdate(current => {
    f.owner.capture(inner, {...f.context, object: innerObject, material: innerMaterial, renderId: 2});
    assert.equal(current.object, f.object); assert.equal(current.material, f.material); assert.equal(current.renderId, 1);
    nested = true; throw failure;
  });
  assert.throws(() => f.owner.capture(f.compile(), f.context), e => e === failure); assert.equal(nested, true);
  assert.deepEqual(Object.fromEntries(Object.keys(initial).map(k => [k, f.frame[k]])), initial);
});
function mrtRig(t) {
  const f = rig(t), target = new THREE.RenderTarget(16, 16, {count: 2});
  target.textures[0].name = 'output'; target.textures[1].name = 'normal';
  const auxiliary = N.uniform(.25).setName('mrtAuxiliary');
  const state = {target, mrt: N.mrt({output: N.output, normal: N.vec4(auxiliary, 0, 0, 1),
    renamed: N.vec4(0, auxiliary, 0, 1)})};
  f.renderer.getRenderTarget = () => state.target; f.renderer.getMRT = () => state.mrt;
  return {...f, target, auxiliary, state};
}
function sourceMRTBuilder(f) {
  const builder = new THREE.WGSLNodeBuilder(f.object, f.renderer);
  builder.scene = f.scene; builder.camera = f.camera; builder.build(); return builder;
}
test('named MRT outputs preserve source attachment ordering and material override construction', t => {
  const f = mrtRig(t); f.target.textures.reverse();
  const override = N.uniform(.625).setName('mrtOverride');
  f.material.mrtNode = N.mrt({normal: N.vec4(override, 0, 1, 1)});
  const d = f.compile(), source = sourceMRTBuilder(f);
  assert.equal(d.vertex, source.vertexShader); assert.equal(d.fragment, source.fragmentShader);
  assert.equal(d.colorCount, 2);
  assert.match(d.fragment, /@location\( 0 \) m0/); assert.match(d.fragment, /@location\( 1 \) m1/);
  const output = /(\w+) = vec4<f32>\( object\.mrtOverride/.exec(d.fragment);
  assert.ok(output); assert.match(d.fragment, new RegExp(`output\\.m0 = ${output[1]};`));
  assert.doesNotMatch(d.fragment, /mrtAuxiliary/);
  const first = f.owner.capture(d, f.context), saved = first.map(bytes => bytes.slice());
  override.value = .875;
  assert.equal(f.compile(), d);
  const second = f.owner.capture(d, {...f.context, renderId: 2});
  assert.ok(floats(first).includes(.625)); assert.ok(floats(second).includes(.875)); assert.deepEqual(first, saved);
});
test('MRT graph keys retain uniform and clear values but invalidate attachment and graph structure before callbacks', t => {
  const f = mrtRig(t); let updates = 0;
  f.material.colorNode = N.uniform(new THREE.Color(.25, .5, .75)).onObjectUpdate(() => { updates++; });
  let d = f.compile();
  f.auxiliary.value = .75; f.state.mrt.setClearColor('normal', 0x123456, .25);
  assert.equal(f.compile(), d); f.owner.capture(d, f.context);
  for (const change of [
    () => { f.target.textures.reverse(); },
    () => { f.target.textures[0].name = 'renamed'; },
    () => { f.target.textures[1].type = THREE.HalfFloatType; },
    () => { f.state.mrt = N.mrt({...f.state.mrt.outputNodes}); },
    () => { f.state.mrt.outputNodes.renamed = N.vec4(.125, .25, .5, 1); f.state.mrt.needsUpdate = true; },
    () => { f.material.mrtNode = N.mrt({renamed: N.vec4(.5, .25, .125, 1)}); },
  ]) {
    change(); const before = updates;
    assert.throws(() => f.owner.captureDraw(d, f.context), {code: 'THREE_NODE_PROGRAM_CHANGED'});
    assert.equal(updates, before);
    const next = f.compile(); assert.notEqual(next, d); d = next;
    assert.equal(d.fragment, sourceMRTBuilder(f).fragmentShader); assert.equal(d.colorCount, 2);
    f.owner.captureDraw(d, {...f.context, renderId: updates + 2});
  }
});
test('MRT attachment mutations during source updates cannot submit a stale output mapping', t => {
  const f = mrtRig(t); let updates = 0;
  f.material.colorNode = N.uniform(new THREE.Color()).onObjectUpdate(() => { updates++; f.target.textures.reverse(); });
  const d = f.compile();
  assert.throws(() => f.owner.captureDraw(d, f.context), {code: 'THREE_NODE_PROGRAM_CHANGED'});
  assert.equal(updates, 1);
});
test('explicit output structs retain all source fragment locations and bypass global MRT output selection', t => {
  const f = mrtRig(t); f.material.fragmentNode = N.outputStruct(N.vec4(.125, .25, .5, 1), N.vec4(.75, .5, .25, 1));
  const d = f.compile(), source = sourceMRTBuilder(f);
  assert.equal(d.vertex, source.vertexShader); assert.equal(d.fragment, source.fragmentShader); assert.equal(d.colorCount, 2);
  assert.doesNotMatch(d.fragment, /mrtAuxiliary/); f.owner.captureDraw(d, f.context);
});
for (const slot of ['fragmentNode', 'outputNode'])
test(`a single canvas attachment consumes location zero without rewriting ${slot}`, t => {
  const f = rig(t);
  f.material[slot] = N.outputStruct(N.vec4(.25, .5, .75, 1), N.uvec4(3, 2, 1, 0));
  const d = f.compile(), source = sourceMRTBuilder(f);
  assert.equal(d.fragment, source.fragmentShader);
  assert.match(d.fragment, /@location\(\s*1\s*\).*vec4<u32>/);
  assert.equal(d.colorCount, 1); assert.deepEqual(d.colorTypes, ['vec4']);
  f.owner.captureDraw(d, f.context);
});
test('renderer MRT context has no effect on the source canvas output', t => {
  const f = mrtRig(t); f.state.target = null;
  const d = f.compile(), source = sourceMRTBuilder(f);
  assert.equal(d.fragment, source.fragmentShader); assert.equal(d.colorCount, 1);
  f.state.mrt = N.mrt({output: N.vec4(.875)});
  assert.equal(f.compile(), d); f.owner.captureDraw(d, f.context);
});
for (const [name, change, code] of [
  ['float atomic storage graph', f => { f.material.colorNode = N.atomicLoad(N.storage(new THREE.StorageBufferAttribute(4, 1), 'float', 4).toAtomic().element(0)); }, 'STORAGE'],
  ['normalized storage attribute graph', f => { const attribute = new THREE.StorageBufferAttribute(4, 3); attribute.normalized = true; f.material.colorNode = N.bufferAttribute(attribute); }, 'ATTRIBUTE'],
  ['material environment texture', f => { f.material.envMap = new THREE.Texture(); }, 'TEXTURE'],
  ['output struct exceeding device locations', f => {
    f.renderer._device = {limits: {maxColorAttachments: 1}};
    f.material.fragmentNode = N.outputStruct(N.vec4(1), N.vec4(.5));
  }, 'MRT'],
  ['lighting slot', f => { f.material.lightsNode = N.vec3(1); }, 'GRAPH'],
  ['transparent double side', f => { f.material.side = THREE.DoubleSide; f.material.transparent = true; }, 'RASTER'],
  ['custom renderer context', f => { f.renderer.contextNode = N.context({unsupportedContextField: true}); }, 'GRAPH'],
  ['spoofed instancing', f => { f.object.isInstancedMesh = true; }, 'OBJECT'],
  ['invalid scene fog graph', f => { f.scene.fogNode = {fog: true}; }, 'FOG'],
]) test(`${name} is explicitly refused`, t => {
  const f = rig(t); change(f); assert.throws(f.compile, {code: `THREE_NODE_PROGRAM_${code}`});
});
test('native storage reads retain source binding order, read-only stage access and live attribute identity', t => {
  const f = rig(t), attribute = new THREE.StorageBufferAttribute(4, 4), storage = N.storage(attribute, 'vec4', 4);
  f.material.positionNode = storage.element(N.vertexIndex).xyz;
  f.material.colorNode = storage.element(0).xyz.mul(f.tint);
  const d = f.compile(), bindings = d.groups.flatMap(group => group.entries.filter(entry => entry.buffer?.type === 'read-only-storage')
    .map(entry => ({group: group.index, ...entry})));
  assert.ok(bindings.length > 0);
  for (const binding of bindings) {
    assert.equal(binding.buffer.hasDynamicOffset, false); assert.equal(binding.buffer.minBindingSize, 64);
    assert.ok((binding.visibility & 3) !== 0); assert.equal(binding.visibility & 4, 0);
  }
  assert.match(d.vertex, /var<storage, read>/); assert.match(d.fragment, /var<storage, read>/);
  assert.doesNotMatch(d.vertex + d.fragment, /var<storage, read_write>/);
  const captured = f.owner.captureDraw(d, f.context);
  assert.equal(captured.storage.length, bindings.length);
  for (const binding of captured.storage) {
    assert.equal(binding.attribute, attribute);
    assert.ok(bindings.some(entry => entry.group === binding.group && entry.binding === binding.binding));
  }
  attribute.array.fill(.25); attribute.needsUpdate = true;
  assert.equal(f.compile(), d, 'upload versions do not recompile a shader');
  storage.value = new THREE.StorageBufferAttribute(4, 4);
  assert.equal(f.compile(), d, 'source NodeStorageBuffer.attribute follows node.value without changing its binding layout');
  const replaced = f.owner.captureDraw(d, {...f.context, renderId: 2});
  assert.ok(replaced.storage.every(binding => binding.attribute === storage.value));
  assert.ok(captured.storage.every(binding => binding.attribute === attribute), 'earlier draw metadata keeps its captured identity');
});
test('native storage supports typed scalar/vector inputs and vec3 padded residency', t => {
  for (const [type, components, array] of [['float', 1, Float32Array], ['ivec2', 2, Int32Array], ['uvec4', 4, Uint32Array], ['vec3', 3, Float32Array]]) {
    const f = rig(t), attribute = new THREE.StorageBufferAttribute(4, components, array);
    f.material.colorNode = N.vec3(N.storage(attribute, type, 4).element(0));
    const d = f.compile(), entry = d.groups.flatMap(group => group.entries).find(value => value.buffer?.type === 'read-only-storage');
    assert.equal(entry.buffer.minBindingSize, 4 * (components === 3 ? 4 : components) * 4);
    if (components === 3) {
      attribute.array = new Float32Array(16); attribute.itemSize = 4;
      assert.equal(f.compile(), d, 'compute normalization keeps the shader shape');
    }
  }
});
test('native storage rejects writes, unsupported shapes and stage limits before node updates', t => {
  const f = rig(t), attribute = new THREE.StorageBufferAttribute(4, 4), storage = N.storage(attribute, 'vec4', 4);
  f.material.colorNode = N.Fn(() => { storage.element(0).assign(N.vec4(1)); return N.vec3(1); })();
  assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_STORAGE'});
  f.material.colorNode = storage.element(0).xyz;
  attribute.normalized = true; assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_STORAGE'}); attribute.normalized = false;
  f.renderer._device = {limits: {maxStorageBufferBindingSize: 32}};
  assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_LIMIT'});
  f.renderer._device.limits = {maxStorageBuffersPerShaderStage: 1};
  f.material.colorNode = storage.element(0).xyz.add(N.storage(new THREE.StorageBufferAttribute(4, 4), 'vec4', 4).element(0).xyz);
  assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_LIMIT'});
});
test('native H8 particle structs preserve padded source layout and shared vertex/fragment storage', t => {
  const f = rig(t), schema = N.struct({position: 'vec3', velocity: 'vec3', C: 'mat3'}, 'FluidParticle');
  const array = new Float32Array(5 * 20), particles = N.instancedArray(array, schema);
  const particle = particles.element(N.instanceIndex);
  f.material.positionNode = particle.get('C').mul(N.positionLocal).add(particle.get('position'));
  f.material.colorNode = particle.get('velocity'); f.object.count = 5;
  const d = f.compile(), draw = f.owner.captureDraw(d, f.context);
  assert.equal(schema.getLength(), 20); assert.equal(particles.value.itemSize, 20);
  assert.equal(particles.value.array, array, 'graphics retains the padded source bytes');
  for (const shader of [d.vertex, d.fragment]) {
    assert.match(shader, /struct FluidParticle/);
    assert.match(shader, /position : vec3<f32>/); assert.match(shader, /velocity : vec3<f32>/);
    assert.match(shader, /C : mat3x3<f32>/); assert.match(shader, /var<storage, read>/);
    assert.doesNotMatch(shader, /var<storage, read_write>/);
  }
  for (const entry of d.groups.flatMap(group => group.entries).filter(entry => entry.buffer?.type === 'read-only-storage'))
    assert.equal(entry.buffer.minBindingSize, 5 * 80);
  assert.ok(draw.storage.length > 0);
  assert.ok(draw.storage.every(binding => binding.attribute === particles.value));
  array.fill(.25); particles.value.needsUpdate = true;
  assert.equal(f.compile(), d, 'host upload versions do not change the struct shader');
});
test('native storage structs retain mixed scalar/vector and matrix fields as 32-bit backing bytes', t => {
  for (const Type of [Float32Array, Int32Array, Uint32Array]) {
    const f = rig(t), schema = N.struct({weight: 'float', code: 'uint', bias: 'ivec2', direction: 'vec3',
      index: 'int', basis: 'mat2', transform: 'mat4'}, 'MixedParticle');
    assert.equal(schema.getLength(), 28);
    const array = new Type(3 * 28), source = N.storage(new THREE.StorageBufferAttribute(array, 28), schema);
    const p = source.element(0);
    f.material.positionNode = p.get('transform').mul(N.vec4(p.get('direction'), 1)).xyz
      .add(N.vec3(p.get('basis').mul(N.vec2(1)), 0));
    f.material.colorNode = N.vec3(p.get('weight'), p.get('code').toFloat(), p.get('index').toFloat())
      .add(N.vec3(p.get('bias'), 0));
    const d = f.compile(), draw = f.owner.captureDraw(d, f.context);
    assert.equal(draw.storage[0].attribute.array, array);
    assert.match(d.fragment, /code : u32/); assert.match(d.fragment, /bias : vec2<i32>/);
    assert.match(d.vertex, /basis : mat2x2<f32>/); assert.match(d.vertex, /transform : mat4x4<f32>/);
    for (const entry of d.groups.flatMap(group => group.entries).filter(entry => entry.buffer?.type === 'read-only-storage'))
      assert.equal(entry.buffer.minBindingSize, 3 * 28 * 4);
  }
});
test('same-size struct schema changes invalidate descriptors before source update callbacks', t => {
  const f = rig(t), schema = N.struct({position: 'vec3', velocity: 'vec3', C: 'mat3'}, 'MutableParticle');
  const particles = N.instancedArray(4, schema); let updates = 0;
  const value = N.uniform(1).onRenderUpdate(() => { updates++; return 1; });
  f.material.positionNode = particles.element(0).get('position');
  f.material.colorNode = particles.element(0).get('velocity').mul(value);
  let d = f.compile();
  for (const mutate of [
    () => { schema.membersLayout[1].type = 'ivec3'; },
    () => { schema.membersLayout[2].name = 'deformation'; },
    () => { [schema.membersLayout[0], schema.membersLayout[1]] = [schema.membersLayout[1], schema.membersLayout[0]]; },
    () => { schema.name = 'RenamedParticle'; },
  ]) {
    mutate(); assert.equal(schema.getLength(), 20);
    assert.throws(() => f.owner.captureDraw(d, f.context), {code: 'THREE_NODE_PROGRAM_CHANGED'});
    assert.equal(updates, 0);
    const next = f.compile(); assert.notEqual(next, d); d = next;
  }
  assert.match(d.fragment, /velocity : vec3<i32>/); assert.match(d.vertex, /struct RenamedParticle/);
  schema.membersLayout[0].atomic = true;
  assert.throws(() => f.owner.captureDraw(d, f.context), {code: 'THREE_NODE_PROGRAM_STORAGE'});
  assert.equal(updates, 0);
});
test('atomic struct member changes invalidate accepted descriptors before node updates', t => {
  const f = rig(t), schema = N.struct({hits: {type: 'uint', atomic: true}, value: 'float'}, 'AtomicRecord');
  const storage = N.storage(new THREE.StorageBufferAttribute(1, 2, Uint32Array), schema, 1).toAtomic();
  let updates = 0;
  const scale = N.uniform(1).onRenderUpdate(() => { updates++; return 1; });
  f.material.colorNode = N.Fn(() => {
    N.atomicAdd(storage.get('hits'), N.uint(1));
    return N.vec3(storage.get('value').mul(scale));
  })();
  const descriptor = f.compile();
  schema.membersLayout[0].atomic = false;
  assert.equal(schema.getLength(), 2, 'the buffer size does not reveal the changed shader interface');
  assert.throws(() => f.owner.captureDraw(descriptor, f.context), {code: 'THREE_NODE_PROGRAM_CHANGED'});
  assert.equal(updates, 0);
});
test('structured storage rejects unsupported layouts, short strides and unmarked atomic members before updates', t => {
  const cases = [
    [{position: {type: 'int', atomic: true}}, 1, Float32Array],
    [{position: 'bool'}, 1, Float32Array],
    [{position: 'bvec4'}, 4, Float32Array],
    [{position: 'NestedParticle'}, 4, Float32Array],
    [{position: 'float', velocity: 'int', id: 'uint'}, 3, Float32Array],
    [{position: 'vec3', velocity: 'vec3', C: 'mat3'}, 19, Float32Array],
    [{position: 'vec4'}, 4, Uint16Array],
  ];
  for (const [members, stride, Type] of cases) {
    const f = rig(t), source = N.storage(new THREE.StorageBufferAttribute(4, stride, Type), N.struct(members));
    let updates = 0;
    f.material.positionNode = N.vec3(source.element(0).get('position'));
    f.material.colorNode = N.uniform(new THREE.Color()).onRenderUpdate(() => { updates++; });
    assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_STORAGE'});
    assert.equal(updates, 0);
  }
  const f = rig(t), source = N.instancedArray(4, N.struct({position: 'vec3', velocity: 'vec3', C: 'mat3'}));
  f.material.positionNode = source.element(0).get('position');
  f.renderer._device = {limits: {maxStorageBufferBindingSize: 319}};
  assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_LIMIT'});
});
test('struct member, matrix-column and whole-element writes are rejected while local copies remain writable', t => {
  for (const write of [
    p => p.element(0).get('position').assign(N.vec3(1)),
    p => p.element(0).get('C').element(0).x.assign(1),
    p => p.element(0).assign(p.element(1)),
  ]) {
    const f = rig(t), particles = N.instancedArray(4, N.struct({position: 'vec3', velocity: 'vec3', C: 'mat3'}));
    f.material.positionNode = N.Fn(() => { write(particles); return N.positionLocal; })();
    assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_STORAGE'});
  }
  const f = rig(t), particles = N.instancedArray(4, N.struct({position: 'vec3', velocity: 'vec3', C: 'mat3'}));
  f.material.positionNode = N.Fn(() => {
    const local = particles.element(0).toVar('localParticle');
    local.get('position').addAssign(N.vec3(.125)); return local.get('position');
  })();
  const d = f.compile(); assert.match(d.vertex, /localParticle\.position =/);
  assert.match(d.vertex, /var<storage, read>/); assert.equal(f.owner.captureDraw(d, f.context).storage.length, 1);
});
test('source missing attributes retain the builder constant fallback without a fake vertex stream', t => {
  const f = rig(t); f.material.positionNode = N.attribute('absent', 'vec3');
  const d = f.compile(); assert.equal(d.attributes.some(a => a.name === 'absent'), false);
  assert.match(d.vertex, /positionLocal = vec3<f32>\( 0\.0, 0\.0, 0\.0 \)/);
});
test('program budget, material disposal and owner identity are enforced', t => {
  const f = rig(t, {maxPrograms: 1}), d = f.compile(), other = new THREE.Mesh(f.object.geometry, f.material);
  assert.throws(() => f.owner.compile(f.material, other, f.context), {code: 'THREE_NODE_PROGRAM_LIMIT'});
  f.material.dispose(); assert.equal(f.owner.diagnostics.programs, 0);
  assert.ok(f.owner.compile(f.material, other, f.context));
  const foreign = rig(t); assert.throws(() => foreign.owner.capture(d, f.context), {code: 'THREE_NODE_PROGRAM_SOURCE'});
  f.owner.dispose(); assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_DISPOSED'});
});


for (const Material of [THREE.MeshBasicMaterial, THREE.MeshToonMaterial, THREE.MeshLambertMaterial,
  THREE.MeshPhongMaterial, THREE.MeshStandardMaterial, THREE.MeshPhysicalMaterial]) {
  test(`source material ${Material.name} retains authored geometry and the pinned surface graph`, t => {
    const f = pbrRig(t, Material), material = f.material;
    delete material.colorNode;
    material.positionNode = N.positionLocal.add(N.vec3(f.shift, 0, 0));
    material.map = dataTexture(); material.map.colorSpace = THREE.SRGBColorSpace;
    assert.equal(hasThreeNodeProgram(material), true);
    assert.equal(hasThreeNodeProgram(new Material()), false, 'ordinary built-ins retain the fixed route');
    const d = f.compile(), draw = f.owner.captureDraw(d, f.context);
    assert.match(d.vertex, /object\.testShift/);
    assert.match(d.fragment, /textureSample/);
    assert.equal(draw.textures.find(binding => binding.texture === material.map).texture.colorSpace, THREE.SRGBColorSpace);
    assert.ok(draw.textures.some(binding => binding.texture === material.map));
    assert.ok(floats(draw.uniforms).includes(.125));
    if (material.isMeshStandardMaterial) assert.match(d.fragment, /fn D_GGX/);
    assert.equal(f.compile(), d);
    material.dispose(); assert.equal(f.owner.diagnostics.programs, 0, 'the source material owns cache lifetime');
  });
}
test('source material H7 Physical maps coexist with compute-authored instanced geometry', t => {
  const f = pbrRig(t, THREE.MeshPhysicalMaterial), material = f.material, vertexCount = f.object.geometry.attributes.position.count;
  delete material.colorNode;
  material.side = THREE.DoubleSide; material.ior = 1.4500000476837158; material.metalness = .5;
  material.map = dataTexture(); material.map.colorSpace = THREE.SRGBColorSpace;
  material.normalMap = dataTexture(); material.specularColorMap = dataTexture();
  material.specularColorMap.colorSpace = THREE.SRGBColorSpace;
  material.metalnessMap = material.roughnessMap = dataTexture();
  const vertices = new THREE.StorageBufferAttribute(new Float32Array(2 * vertexCount * 2 * 4), 4);
  const storage = N.storage(vertices, 'vec4', vertices.count), index = N.instanceIndex.mul(N.uint(vertexCount)).add(N.vertexIndex).mul(N.uint(2));
  material.positionNode = storage.element(index).xyz;
  material.normalNode = N.transformNormalToView(storage.element(index.add(N.uint(1))).xyz).toVarying();
  f.object.count = 2;
  const d = f.compile(), draw = f.owner.captureDraw(d, f.context);
  assert.match(d.vertex, /instance_index/); assert.match(d.vertex, /vertex_index/);
  assert.match(d.vertex, /var<storage, read>/); assert.match(d.fragment, /fn D_GGX/);
  assert.ok(draw.storage.some(binding => binding.attribute === vertices));
  const sampled = draw.textures.filter(binding => binding.isSampledTexture).map(binding => binding.texture);
  assert.equal(sampled.length, 4, 'map, specular color, shared metallic/roughness map and source DFG');
  for (const texture of [material.map, material.specularColorMap, material.metalnessMap]) assert.ok(sampled.includes(texture));
  assert.equal(sampled.includes(material.normalMap), false, 'authored H7 normalNode overrides the normal map');
  assert.ok(sampled.some(texture => texture.name === 'DFG_LUT'));
  assert.ok(floats(draw.uniforms).includes(Math.fround(material.ior)));
});
test('source material preparation preserves builder and NodeFrame source identities', t => {
  const f = pbrRig(t, THREE.MeshStandardMaterial), material = f.material, seen = [];
  delete material.colorNode;
  material.map = dataTexture(); material.color.setRGB(.125, .375, .625);
  const offset = N.uniform(0).onObjectUpdate(frame => {
    seen.push([frame.material, frame.object, frame.scene, frame.camera]); return frame.material.roughness;
  });
  material.positionNode = N.Fn(builder => {
    seen.push([builder.material, builder.object, builder.scene, builder.camera]);
    assert.equal(builder.context.material, material);
    return N.positionLocal.add(N.vec3(offset, 0, 0));
  })();
  const d = f.compile(), first = f.owner.captureDraw(d, f.context);
  assert.ok(seen.length >= 2);
  for (const context of seen) assert.deepEqual(context, [material, f.object, f.scene, f.camera]);
  for (const value of [.125, .375, .625]) assert.ok(floats(first.uniforms).includes(value));
  material.color.setRGB(.75, .5, .25); material.roughness = .875;
  assert.equal(f.compile(), d);
  const second = f.owner.captureDraw(d, {...f.context, renderId: 2});
  for (const value of [.75, .5, .25, .875]) assert.ok(floats(second.uniforms).includes(value));
  assert.notDeepEqual(second.uniforms, first.uniforms);
});
test('source material graph edits, removed authored slots and Physical feature switches rebuild correctly', t => {
  const f = pbrRig(t, THREE.MeshPhysicalMaterial), material = f.material;
  delete material.colorNode;
  material.positionNode = N.positionLocal.add(N.vec3(f.shift, 0, 0));
  const before = f.compile(); assert.match(before.vertex, /testShift/);
  material.clearcoat = .5;
  const enabled = f.compile(); assert.notEqual(enabled, before); assert.match(enabled.fragment, /clearcoatSpecularDirect/);
  material.clearcoat = .75; assert.equal(f.compile(), enabled);
  material.positionNode = N.positionLocal;
  const changed = f.compile(); assert.notEqual(changed, enabled); assert.doesNotMatch(changed.vertex, /testShift/);
  delete material.positionNode;
  const removed = f.compile(); assert.notEqual(removed, changed); assert.equal(hasThreeNodeProgram(material), false);
  material.clearcoat = 0;
  const disabled = f.compile(); assert.notEqual(disabled, removed); assert.doesNotMatch(disabled.fragment, /clearcoatSpecularDirect/);
  assert.equal(f.owner.diagnostics.programs, 1);
});
test('source material compatible map replacements retain programs and immutable draw captures', t => {
  const f = pbrRig(t, THREE.MeshStandardMaterial), material = f.material;
  delete material.colorNode; material.positionNode = N.positionLocal;
  material.map = dataTexture(); material.map.offset.set(.125, .25);
  const original = material.map, d = f.compile(), first = f.owner.captureDraw(d, f.context), saved = first.uniforms.map(bytes => bytes.slice());
  const replacement = dataTexture(); replacement.offset.set(.375, .625); material.map = replacement;
  assert.equal(f.compile(), d);
  const second = f.owner.captureDraw(d, {...f.context, renderId: 2});
  assert.ok(first.textures.some(binding => binding.texture === original));
  assert.ok(second.textures.some(binding => binding.texture === replacement));
  assert.equal(second.textures.some(binding => binding.texture === original), false);
  assert.deepEqual(first.uniforms, saved); assert.notDeepEqual(second.uniforms, first.uniforms);
  assert.ok(floats(second.uniforms).includes(.375)); assert.ok(floats(second.uniforms).includes(.625));
});
test('source material map topology, UV channels and normal mode invalidate the graph before callbacks', t => {
  const f = pbrRig(t, THREE.MeshStandardMaterial), material = f.material;
  delete material.colorNode; let calls = 0;
  material.positionNode = N.positionLocal.add(N.vec3(N.uniform(0).onObjectUpdate(() => ++calls), 0, 0));
  const noMap = f.compile();
  material.map = dataTexture();
  assert.throws(() => f.owner.captureDraw(noMap, f.context), {code: 'THREE_NODE_PROGRAM_CHANGED'}); assert.equal(calls, 0);
  const mapped = f.compile(); assert.notEqual(mapped, noMap);
  material.metalnessMap = material.roughnessMap = dataTexture();
  const shared = f.compile(), first = f.owner.captureDraw(shared, f.context);
  material.metalnessMap = dataTexture();
  assert.throws(() => f.owner.captureDraw(shared, {...f.context, renderId: 2}), {code: 'THREE_NODE_PROGRAM_CHANGED'}); assert.equal(calls, 1);
  const split = f.compile(); assert.notEqual(split, shared);
  const second = f.owner.captureDraw(split, {...f.context, renderId: 2});
  assert.equal(second.textures.filter(binding => binding.isSampledTexture).length,
    first.textures.filter(binding => binding.isSampledTexture).length + 1);
  f.object.geometry.setAttribute('uv1', f.object.geometry.attributes.uv.clone());
  material.map.channel = 1;
  const uv1 = f.compile(); assert.notEqual(uv1, split); assert.ok(uv1.attributes.some(attribute => attribute.name === 'uv1'));
  material.normalMap = dataTexture();
  const tangent = f.compile(); assert.match(tangent.fragment, /dFdx|dpdx/);
  material.normalMapType = THREE.ObjectSpaceNormalMap;
  assert.throws(() => f.owner.captureDraw(tangent, {...f.context, renderId: 3}), {code: 'THREE_NODE_PROGRAM_CHANGED'});
  const objectNormal = f.compile(); assert.notEqual(objectNormal, tangent);
});
test('source material references switch correctly between alternating objects and maps', t => {
  const f = pbrRig(t, THREE.MeshStandardMaterial), a = f.material;
  delete a.colorNode; a.positionNode = N.positionLocal; a.map = dataTexture(); a.map.offset.x = .125;
  a.color.setRGB(.125, .25, .375);
  const b = new THREE.MeshStandardMaterial({map: dataTexture()}); b.positionNode = N.positionLocal; b.map.offset.x = .625;
  b.color.setRGB(.625, .75, .875);
  const objectB = new THREE.Mesh(f.object.geometry, b); f.scene.add(objectB); f.scene.updateMatrixWorld();
  const contextB = {...f.context, object: objectB, material: b};
  const da = f.compile(), db = f.owner.compile(b, objectB, contextB);
  for (const [descriptor, context, material, value] of [[da, f.context, a, .125], [db, contextB, b, .625], [da, f.context, a, .125]]) {
    const draw = f.owner.captureDraw(descriptor, context);
    assert.ok(draw.textures.some(binding => binding.texture === material.map));
    assert.equal(draw.textures.some(binding => binding.texture === (material === a ? b.map : a.map)), false);
    assert.ok(floats(draw.uniforms).includes(value));
  }
});
for (const Material of [THREE.MeshBasicMaterial, THREE.MeshBasicNodeMaterial,
  THREE.MeshStandardMaterial, THREE.MeshStandardNodeMaterial]) {
  test(`${Material.name} preserves inert legacy compile hooks on the native source route`, t => {
    const f = rig(t), material = new Material(), calls = [];
    const beforeCompile = function () { calls.push(this); throw new Error('WebGL-only hook must not execute'); };
    material.onBeforeCompile = beforeCompile;
    material.positionNode = N.positionLocal;
    f.object.material = material;
    const context = {...f.context, material};
    const source = new THREE.WGSLNodeBuilder(f.object, f.renderer);
    source.scene = f.scene; source.camera = f.camera;
    if (material.isMeshStandardMaterial) source.lightsNode = N.lights([]);
    source.build();
    const descriptor = f.owner.compile(material, f.object, context);
    const canonical = shader => shader.replace(/NodeBuffer_\d+/g, 'NodeBuffer');
    assert.equal(canonical(descriptor.vertex), canonical(source.vertexShader));
    assert.equal(canonical(descriptor.fragment), canonical(source.fragmentShader));
    f.owner.captureDraw(descriptor, context);
    assert.equal(material.onBeforeCompile, beforeCompile, 'the public hook keeps its source identity');
    assert.deepEqual(calls, [], 'neither pinned source nor candidate executes the legacy hook');

    const replacement = function () { calls.push(this); throw new Error('Replacement hook must remain inert'); };
    const initialSourceKey = material.customProgramCacheKey();
    material.onBeforeCompile = replacement;
    assert.equal(f.owner.compile(material, f.object, context), descriptor,
      'assigning the inert hook alone does not invalidate source rendering');
    if (!material.isNodeMaterial) {
      assert.notEqual(material.customProgramCacheKey(), initialSourceKey);
      assert.equal(material.customProgramCacheKey(), replacement.toString(), 'the default source key keeps the public hook text');
    }
    material.needsUpdate = true;
    const rebuilt = f.owner.compile(material, f.object, {...context, renderId: 2});
    assert.notEqual(rebuilt, descriptor, 'normal source material invalidation still rebuilds the program');
    f.owner.captureDraw(rebuilt, {...context, renderId: 2});
    assert.equal(canonical(rebuilt.vertex), canonical(source.vertexShader));
    assert.equal(canonical(rebuilt.fragment), canonical(source.fragmentShader));
    assert.equal(material.onBeforeCompile, replacement);
    assert.deepEqual(calls, []);

    material.customProgramCacheKey = () => { assert.fail('Unsupported cache-key effects must not execute'); };
    assert.throws(() => f.owner.compile(material, f.object, context), {code: 'THREE_NODE_PROGRAM_HOOK'});
  });
}

test('native legacy hooks with custom cache-key coercion refuse before executing it', t => {
  for (const Material of [THREE.MeshBasicMaterial, THREE.MeshBasicNodeMaterial]) {
    for (const [key, accessor] of [['toString', false], ['toString', true], [Symbol.toPrimitive, false], [Symbol.toPrimitive, true]]) {
      const f = rig(t), material = new Material();
      const hook = () => { assert.fail('Legacy compile body is inert'); };
      const effect = () => { assert.fail('Custom coercion must not run during admission'); };
      Object.defineProperty(hook, key, accessor ? {get: effect} : {value: effect});
      material.onBeforeCompile = hook; material.positionNode = N.positionLocal; f.object.material = material;
      assert.throws(() => f.owner.compile(material, f.object, {...f.context, material}), {code: 'THREE_NODE_PROGRAM_HOOK'});
      assert.equal(material.onBeforeCompile, hook);
      assert.equal(f.owner.diagnostics.programs, 0);
    }
  }
});

test('opaque callable legacy hooks refuse without probing Proxy traps', t => {
  const f = rig(t); let traps = 0;
  const effect = () => { traps++; throw new Error('Opaque hook was probed'); };
  const hook = new Proxy(() => {}, {get: effect, getOwnPropertyDescriptor: effect, getPrototypeOf: effect});
  f.material.onBeforeCompile = hook;
  assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_HOOK'});
  assert.equal(traps, 0); assert.equal(f.material.onBeforeCompile, hook);
  assert.equal(f.owner.diagnostics.programs, 0);
});

test('source material conversion refuses unregistered classes, custom program keys and incompatible map inputs', t => {
  const f = pbrRig(t, THREE.MeshStandardMaterial), material = f.material;
  const Custom = class extends THREE.MeshStandardMaterial {};
  const custom = new Custom(); custom.type = 'UnregisteredApplicationMaterial'; custom.positionNode = N.positionLocal;
  assert.throws(() => f.owner.compile(custom, f.object, {...f.context, material: custom}), {code: 'THREE_NODE_PROGRAM_MATERIAL'});
  const originalConversion = f.renderer.library.fromMaterial;
  f.renderer.library.fromMaterial = () => new THREE.MeshStandardNodeMaterial();
  assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_MATERIAL'}); f.renderer.library.fromMaterial = originalConversion;
  material.customProgramCacheKey = () => 'custom';
  assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_HOOK'}); delete material.customProgramCacheKey;
  material.envMap = dataTexture();
  assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_ENVIRONMENT'}); material.envMap = null;
  material.map = new THREE.CubeTexture(); assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_TEXTURE'});
});

test('source material maps and authored samples rebuild when a shared binding separates', t => {
  const f = pbrRig(t, THREE.MeshBasicMaterial), material = f.material;
  material.map = dataTexture(); const sampled = N.texture(material.map);
  material.colorNode = N.materialColor.mul(sampled);
  const shared = f.compile();
  assert.equal(f.owner.captureDraw(shared, f.context).textures.filter(binding => binding.isSampledTexture).length, 1);
  material.map = dataTexture();
  const separate = f.compile(); assert.notEqual(separate, shared);
  const draw = f.owner.captureDraw(separate, {...f.context, renderId: 2});
  const textures = draw.textures.filter(binding => binding.isSampledTexture).map(binding => binding.texture);
  assert.equal(textures.length, 2); assert.ok(textures.includes(material.map)); assert.ok(textures.includes(sampled.value));
});

test('source material map capture respects source reference-update order', t => {
  const f = pbrRig(t, THREE.MeshBasicMaterial), material = f.material, original = dataTexture(), replacement = dataTexture();
  material.map = original;
  const lateChange = N.uniform(1).onObjectUpdate(() => { material.map = replacement; return 1; });
  material.colorNode = N.materialColor.mul(lateChange);
  const d = f.compile(), first = f.owner.captureDraw(d, f.context);
  assert.equal(material.map, replacement);
  assert.ok(first.textures.some(binding => binding.texture === original), 'the source map reference updates before this fragment callback');
  assert.equal(first.textures.some(binding => binding.texture === replacement), false);
  assert.equal(f.compile(), d);
  const second = f.owner.captureDraw(d, {...f.context, renderId: 2});
  assert.ok(second.textures.some(binding => binding.texture === replacement));
});


function sunRig(t) {
  const f = pbrRig(t, THREE.MeshPhysicalMaterial), sun = new SunLight(new THREE.Color(.125, .25, .5), 2), group = new THREE.Group();
  for (const light of f.lights) f.scene.remove(light);
  group.position.set(3, .25, -2); sun.position.set(-4, 10, 8); group.add(sun); f.scene.add(group); f.scene.updateMatrixWorld();
  f.renderer.shadowMap = {enabled: false}; f.renderer.library.addLight(SunLightNode, SunLight);
  const context = {...f.context, lights: [sun]};
  return {...f, sun, group, context, compile: () => f.owner.compile(f.material, f.object, context)};
}
function hasVector(packets, values) {
  return packets.some(bytes => {
    const words = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4);
    return words.some((_, index) => values.every((value, offset) => words[index + offset] === value));
  });
}
test('registered pinned SunLight uses source position-to-origin lighting with no shadow bindings', t => {
  const f = sunRig(t), d = f.compile(), draw = f.owner.captureDraw(d, f.context);
  assert.equal(f.sun.target, undefined);
  assert.ok(hasVector(draw.uniforms, [-1, 10.25, 6]), 'the source world-space light position reaches the render group');
  assert.ok(hasVector(draw.uniforms, [.25, .5, 1]), 'the analytic source node applies color times intensity');
  assert.match(d.fragment, /fn D_GGX/);
  const direction = /(\w+) = \( render\.cameraViewMatrix \* (\w+) \);/.exec(d.fragment);
  assert.ok(direction, 'the source sun direction uses the view matrix');
  assert.ok(new RegExp(`${direction[2]} = vec4<f32>\\( render\\.\\w+, 0\\.0 \\);`).test(d.fragment), 'a direction has zero homogeneous translation');
  assert.ok(new RegExp(`normalize\\( ${direction[1]}\\.xyz \\)`).test(d.fragment), 'the transformed source direction is normalized');
  assert.doesNotMatch(d.fragment, /texture_depth|textureSampleCompare/);
  assert.ok(draw.textures.every(binding => binding.texture.name === 'DFG_LUT'));
  assert.equal(f.sun.shadow.map, null); assert.equal(f.sun._listeners.dispose.length, 1);
});
test('registered SunLight retains one source FRAME node across objects and graph replacements', t => {
  const f = sunRig(t), first = f.compile();
  assert.ok(hasVector(f.owner.capture(first, f.context), [.25, .5, 1]));
  const material = new THREE.MeshStandardMaterial(); material.colorNode = N.vec3(.5);
  const object = new THREE.Mesh(f.object.geometry, material); f.scene.add(object);
  f.sun.intensity = 3; f.sun.position.set(-2, 4, 6); f.scene.updateMatrixWorld();
  const context = {...f.context, material, object, renderId: 2};
  const second = f.owner.compile(material, object, context), captured = f.owner.capture(second, context);
  assert.ok(hasVector(captured, [.25, .5, 1]), 'same-frame compilation does not repeat the shared analytic update');
  assert.ok(hasVector(captured, [1, 4.25, 4]), 'source light position still updates for a new render');
  material.roughnessNode = N.float(.375);
  const replacement = f.owner.compile(material, object, context); assert.notEqual(replacement, second);
  assert.ok(hasVector(f.owner.capture(replacement, {...context, renderId: 3}), [.25, .5, 1]));
  assert.ok(hasVector(f.owner.capture(replacement, {...context, renderId: 4, frameId: 2}), [.375, .75, 1.5]));
  assert.equal(f.sun._listeners.dispose.length, 1, 'all builders retain the original cached analytic node');
});
test('registered SunLight uses the source shared identity across renderer owners', t => {
  const a = sunRig(t), first = a.compile(); a.owner.capture(first, a.context);
  const b = pbrRig(t, THREE.MeshStandardMaterial); b.renderer.library.addLight(SunLightNode, SunLight);
  a.sun.intensity = 4;
  const context = {...b.context, lights: [a.sun], renderId: 7, frameId: 3};
  const second = b.owner.compile(b.material, b.object, context);
  assert.ok(hasVector(b.owner.capture(second, context), [.5, 1, 2]));
  assert.equal(a.sun._listeners.dispose.length, 1, 'a second renderer must not instantiate a duplicate source light node');
});
test('registered direct-light method and constructor edits retain source cache until graph replacement', t => {
  const f = pbrRig(t, THREE.MeshLambertMaterial); let setups = 0;
  class CustomLight extends THREE.Light {}
  class OtherLight extends THREE.Light {}
  class CustomNode extends THREE.AnalyticLightNode {
    setupDirect() { setups++; return {lightDirection: N.vec3(1, 0, 0), lightColor: this.colorNode}; }
  }
  const light = new CustomLight(); f.scene.add(light);
  f.renderer.library.addLight(CustomNode, CustomLight); f.renderer.library.addLight(CustomNode, OtherLight);
  const context = {...f.context, lights: [light]}, first = f.owner.compile(f.material, f.object, context);
  const sourceLights = N.lights([light]), sourceKey = sourceLights.customCacheKey(), setupCount = setups;
  CustomNode.prototype.setupDirect = function() { setups++; return {lightDirection: N.vec3(0, 1, 0), lightColor: this.colorNode}; };
  assert.equal(sourceLights.customCacheKey(), sourceKey);
  assert.equal(f.owner.compile(f.material, f.object, context), first);
  assert.doesNotThrow(() => f.owner.capture(first, context));
  Object.setPrototypeOf(light, OtherLight.prototype);
  assert.equal(sourceLights.customCacheKey(), sourceKey, 'the pinned light key retains this source identity');
  assert.equal(f.owner.compile(f.material, f.object, context), first);
  assert.doesNotThrow(() => f.owner.capture(first, {...context, renderId: 2}));
  assert.equal(setups, setupCount, 'warm method and registry-constructor edits cannot replay source setup');
  f.material.colorNode = N.vec3(.625);
  const changed = f.owner.compile(f.material, f.object, context); assert.notEqual(changed, first);
  assert.notEqual(changed.fragment, first.fragment);
  const source = new THREE.WGSLNodeBuilder(f.object, f.renderer);
  source.scene = f.scene; source.camera = f.camera; source.lightsNode = sourceLights; source.build();
  assert.equal(changed.vertex, source.vertexShader); assert.equal(changed.fragment, source.fragmentShader);
  assert.doesNotThrow(() => f.owner.capture(changed, {...context, renderId: 3}));
});
test('registered light remapping retains the source cached node across graph rebuilds', t => {
  const f = sunRig(t), first = f.compile(); let updates = 0, replacements = 0;
  f.material.colorNode = N.uniform(new THREE.Color(.5, .5, .5)).onObjectUpdate(() => { updates++; });
  class ReplacementNode extends THREE.AnalyticLightNode {
    constructor(light) { super(light); replacements++; }
    setupDirect() { return {lightDirection: N.vec3(0, 0, 1), lightColor: this.colorNode}; }
  }
  f.renderer.library.lightNodes.set(SunLight, ReplacementNode);
  const changed = f.compile(), source = new THREE.WGSLNodeBuilder(f.object, f.renderer);
  assert.notEqual(changed, first, 'the material graph edit requests fresh construction');
  source.scene = f.scene; source.camera = f.camera; source.lightsNode = N.lights([f.sun]); source.build();
  assert.equal(changed.vertex, source.vertexShader); assert.equal(changed.fragment, source.fragmentShader);
  assert.equal(replacements, 0, 'both new builders retain the original source light node');
  assert.equal(updates, 0, 'construction does not execute update callbacks');
  f.owner.capture(changed, f.context); assert.equal(updates, 1);
  const fresh = new SunLight(), context = {...f.context, lights: [fresh]};
  const replacement = f.owner.compile(f.material, f.object, context);
  assert.equal(replacements, 1, 'a fresh light identity uses the newly registered class');
  const freshSource = new THREE.WGSLNodeBuilder(f.object, f.renderer);
  freshSource.scene = f.scene; freshSource.camera = f.camera; freshSource.lightsNode = N.lights([fresh]); freshSource.build();
  assert.equal(replacement.fragment, freshSource.fragmentShader); assert.notEqual(replacement.fragment, changed.fragment);
});
test('registered SunLight respects disabled shadows and refuses unsupported active shadow effects before updates', t => {
  const f = sunRig(t); let updates = 0;
  f.material.colorNode = N.uniform(new THREE.Color(.5, .5, .5)).onObjectUpdate(() => { updates++; });
  f.renderer.library.lightNodes.delete(SunLight);
  assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_LIGHTS'});
  f.renderer.library.addLight(SunLightNode, SunLight);
  f.sun.castShadow = true; f.object.receiveShadow = true;
  f.renderer.shadowMap.enabled = true; f.renderer.shadowMap.type = THREE.PCFShadowMap;
  f.sun.shadow.filterNode = N.float(1);
  assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_SHADOW'}); f.sun.shadow.filterNode = null;
  f.sun.shadow.shadowNode = {isNode: true};
  assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_SHADOW'}); f.sun.shadow.shadowNode = undefined;
  f.sun.map = dataTexture(); assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_LIGHTS'}); f.sun.map = null;
  f.sun.colorNode = () => N.vec3(1); assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_LIGHTS'});
  assert.equal(updates, 0); assert.equal(f.owner.diagnostics.programs, 0);
  f.sun.colorNode = null; f.renderer.shadowMap.enabled = false;
  const descriptor = f.compile();
  assert.doesNotMatch(descriptor.fragment, /texture_depth|textureSampleCompare/);
  assert.equal(f.sun.shadow.map, null); assert.equal(updates, 0);
});
test('registered direct analytic nodes retain source lifecycle and native graph resource admission', t => {
  for (const kind of ['prototype lifecycle', 'instance lifecycle', 'storage write']) {
    const f = pbrRig(t, THREE.MeshLambertMaterial), lifecycle = []; let updates = 0;
    f.material.colorNode = N.uniform(new THREE.Color(.5, .5, .5)).onObjectUpdate(() => { updates++; });
    class CustomLight extends THREE.Light {}
    class CustomNode extends THREE.AnalyticLightNode {
      constructor(light) { super(light); if (kind === 'instance lifecycle') this.updateType = 'object'; }
      setupDirect() {
        const lightColor = kind === 'storage write' ? N.Fn(() => {
          N.storage(new THREE.StorageBufferAttribute(1, 4), 'vec4', 1).element(0).assign(N.vec4(1)); return N.vec3(1);
        })() : this.colorNode;
        return {lightDirection: N.vec3(0, 1, 0), lightColor};
      }
      update(frame) { lifecycle.push([frame.renderer, frame.object, frame.frameId, frame.renderId]); super.update(frame); }
    }
    if (kind === 'prototype lifecycle') CustomNode.prototype.update = function(frame) {
      lifecycle.push([frame.renderer, frame.object, frame.frameId, frame.renderId]);
      THREE.AnalyticLightNode.prototype.update.call(this, frame);
    };
    const light = new CustomLight(); f.scene.add(light); f.renderer.library.addLight(CustomNode, CustomLight);
    const context = {...f.context, lights: [light]};
    if (kind === 'storage write') {
      assert.throws(() => f.owner.compile(f.material, f.object, context), {code: 'THREE_NODE_PROGRAM_STORAGE'});
      assert.equal(updates, 0); assert.deepEqual(lifecycle, []); assert.equal(f.owner.diagnostics.programs, 0);
      continue;
    }
    const descriptor = f.owner.compile(f.material, f.object, context), source = new THREE.WGSLNodeBuilder(f.object, f.renderer);
    source.scene = f.scene; source.camera = f.camera; source.lightsNode = N.lights([light]); source.build();
    assert.equal(descriptor.vertex, source.vertexShader); assert.equal(descriptor.fragment, source.fragmentShader);
    assert.equal(updates, 0); assert.deepEqual(lifecycle, []);
    const contexts = [context, {...context, renderId: 2}], sourceFrame = new THREE.NodeFrame();
    for (const call of contexts) {
      Object.assign(sourceFrame, call, {renderer: f.renderer});
      for (const node of source.updateNodes) sourceFrame.updateNode(node);
    }
    const expected = lifecycle.splice(0); updates = 0;
    for (const call of contexts) f.owner.capture(descriptor, call);
    assert.deepEqual(lifecycle, expected, 'the original NodeFrame controls authored analytic update frequency');
    assert.equal(lifecycle.length, kind === 'instance lifecycle' ? 2 : 1);
    assert.equal(updates, 2);
  }
});

for (const family of ['Basic', 'Toon', 'Lambert', 'Phong', 'Standard', 'Physical'])
for (const Material of [THREE[`Mesh${family}Material`], THREE[`Mesh${family}NodeMaterial`]])
test(`${Material.name} retains source AO and baked light maps with independent queued values`, t => {
  const f = pbrRig(t, Material); f.material.colorNode = null;
  if (family === 'Basic') f.context.lights = [];
  const ao = dataTexture(), light = dataTexture(); ao.channel = 1; light.channel = 2;
  for (const name of ['uv1', 'uv2']) f.object.geometry.setAttribute(name, f.object.geometry.attributes.uv.clone());
  Object.assign(f.material, {aoMap: ao, aoMapIntensity: .3125, lightMap: light, lightMapIntensity: 2.625});
  const d = f.compile(), source = new THREE.WGSLNodeBuilder(f.object, f.renderer);
  source.material = f.material; source.context.material = f.material;
  source.scene = f.scene; source.camera = f.camera; source.lightsNode = N.lights(f.context.lights);
  source.build();
  assert.equal(d.vertex, source.vertexShader); assert.equal(d.fragment, source.fragmentShader);
  assert.ok(d.attributes.some(attribute => attribute.name === 'uv1'));
  assert.ok(d.attributes.some(attribute => attribute.name === 'uv2'));
  assert.match(d.fragment, /AmbientOcclusion = .*\.x - 1\.0/);
  if (family === 'Basic') assert.match(d.fragment, /0\.3183098861837907/);
  if (family === 'Standard' || family === 'Physical') assert.match(d.fragment, /indirectSpecular/);
  const first = f.owner.captureDraw(d, f.context), saved = first.uniforms.map(bytes => bytes.slice());
  assert.ok(first.textures.some(binding => binding.texture === ao));
  assert.ok(first.textures.some(binding => binding.texture === light));
  assert.ok(floats(first.uniforms).includes(.3125)); assert.ok(floats(first.uniforms).includes(2.625));
  f.material.aoMapIntensity = .8125; f.material.lightMapIntensity = 4.125; light.offset.set(.375, .625);
  const second = f.owner.captureDraw(d, {...f.context, renderId: 2});
  assert.equal(f.compile(), d, 'live light/AO intensity and UV transforms retain the shader');
  assert.ok(floats(second.uniforms).includes(.8125)); assert.ok(floats(second.uniforms).includes(4.125));
  assert.deepEqual(first.uniforms, saved);
  const replacement = dataTexture(); replacement.channel = 2; f.material.lightMap = replacement;
  assert.equal(f.compile(), d, 'compatible map replacement retains the binding layout');
  const third = f.owner.captureDraw(d, {...f.context, renderId: 3});
  assert.ok(third.textures.some(binding => binding.texture === replacement));
  assert.ok(first.textures.some(binding => binding.texture === light));
  assert.deepEqual(first.uniforms, saved);
});

for (const Material of [THREE.MeshBasicNodeMaterial, THREE.MeshPhysicalNodeMaterial])
test(`${Material.name} captures authored AO without admitting custom lighting contexts`, t => {
  const f = pbrRig(t, Material); f.context.lights = [];
  f.material.aoNode = N.uniform(.4375).setName('sourceAO');
  const d = f.compile(), first = f.owner.capture(d, f.context);
  assert.match(d.fragment, /AmbientOcclusion = object\.sourceAO/);
  assert.ok(floats(first).includes(.4375));
  f.material.aoNode.value = .6875;
  const second = f.owner.capture(d, {...f.context, renderId: 2});
  assert.equal(f.compile(), d); assert.ok(floats(second).includes(.6875));
  assert.ok(floats(first).includes(.4375));
  f.material.aoNode = new THREE.AONode(N.float(.5));
  assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_LIGHTS'});
  f.material.aoNode = null; f.material.colorNode = new THREE.IrradianceNode(N.materialLightMap);
  assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_LIGHTS'});
});

test('Basic baked lighting follows renderer lighting enablement and ignores scene light admission', t => {
  const f = pbrRig(t, THREE.MeshBasicMaterial); f.material.lightMap = dataTexture();
  f.context.lights = [new THREE.RectAreaLight()];
  const enabled = f.compile(); assert.match(enabled.fragment, /0\.3183098861837907/);
  f.renderer.lighting.enabled = false;
  const disabled = f.compile(); assert.notEqual(disabled, enabled);
  assert.doesNotMatch(disabled.fragment, /0\.3183098861837907/);
  f.renderer.lighting.enabled = true;
  assert.equal(f.compile().fragment, enabled.fragment);
});

test('AO and light maps retain shared texture bindings until their aliases separate', t => {
  const f = pbrRig(t, THREE.MeshBasicMaterial); f.context.lights = [];
  const shared = dataTexture(); f.material.aoMap = shared; f.material.lightMap = shared;
  const first = f.compile(), draw = f.owner.captureDraw(first, f.context);
  assert.equal(draw.textures.filter(binding => binding.isSampledTexture).length, 1);
  f.material.aoMap = dataTexture();
  const second = f.compile(); assert.notEqual(second, first);
  const next = f.owner.captureDraw(second, {...f.context, renderId: 2});
  assert.equal(next.textures.filter(binding => binding.isSampledTexture).length, 2);
  assert.ok(next.textures.some(binding => binding.texture === f.material.aoMap));
  assert.ok(draw.textures.every(binding => binding.texture === shared));
});

test('identical native shaders retain independent builders, callbacks and draw bytes', t => {
  const f = rig(t), calls = [], descriptors = [], packets = [];
  for (const [index, color] of [[0, [.125, .25, .375]], [1, [.625, .75, .875]]]) {
    const material = new THREE.MeshBasicNodeMaterial();
    material.colorNode = N.uniform(new THREE.Color(...color)).setName('sharedTint')
      .onObjectUpdate(frame => { calls.push(frame.object); return frame.object.userData.tint; });
    const object = new THREE.Mesh(new THREE.PlaneGeometry(), material);
    object.userData.tint = new THREE.Color(...color); object.position.x = index + 1;
    f.scene.add(object); f.scene.updateMatrixWorld();
    const context = {...f.context, object, material};
    const descriptor = f.owner.compile(material, object, context);
    descriptors.push(descriptor); packets.push(f.owner.captureDraw(descriptor, context));
    t.after(() => { object.geometry.dispose(); material.dispose(); });
  }
  const [a, b] = descriptors, first = packets[0].uniforms.map(bytes => bytes.slice());
  assert.notEqual(a, b); assert.notEqual(a.key, b.key);
  assert.equal(a.vertex, b.vertex); assert.equal(a.fragment, b.fragment);
  assert.equal(f.owner.diagnostics.programs, 2);
  assert.equal(f.owner.diagnostics.shaderBytes, 2 * (a.vertex.length + a.fragment.length));
  assert.equal(calls.length, 2); assert.notEqual(calls[0], calls[1]);
  assert.notDeepEqual(packets[0].uniforms, packets[1].uniforms);
  calls[1].userData.tint.setRGB(.5, .25, .125);
  f.owner.captureDraw(b, {...f.context, object: calls[1], material: calls[1].material, renderId: 2});
  assert.deepEqual(packets[0].uniforms, first, 'sharing source never aliases accepted uniform bytes');
  assert.equal(calls.length, 3);
  assert.equal(calls[2], calls[1], 'the second builder updates its own source object');
  f.owner.release(a);
  assert.equal(f.owner.diagnostics.shaderBytes, 2 * (b.vertex.length + b.fragment.length));
  f.owner.captureDraw(b, {...f.context, object: calls[1], material: calls[1].material, renderId: 3});
  f.owner.release(b);
  assert.equal(f.owner.diagnostics.programs, 0); assert.equal(f.owner.diagnostics.shaderBytes, 0);
});

test('native shader budgets count shared pairs once and only reclaim the final replacement owner', t => {
  const probe = rig(t), original = probe.compile(), bytes = 2 * (original.vertex.length + original.fragment.length);
  const f = rig(t, {maxShaderBytes: bytes}), first = f.compile();
  const material = f.material.clone(), object = new THREE.Mesh(new THREE.PlaneGeometry(), material);
  f.scene.add(object); f.scene.updateMatrixWorld();
  const context = {...f.context, object, material};
  const second = f.owner.compile(material, object, context), saved = material.colorNode;
  t.after(() => { object.geometry.dispose(); material.dispose(); });
  assert.equal(first.vertex, second.vertex); assert.equal(first.fragment, second.fragment);
  assert.equal(f.owner.diagnostics.shaderBytes, bytes);
  material.colorNode = N.vec3(.125, .25, .5);
  assert.throws(() => f.owner.compile(material, object, context), {code: 'THREE_NODE_PROGRAM_LIMIT'});
  assert.equal(f.owner.diagnostics.programs, 2); assert.equal(f.owner.diagnostics.shaderBytes, bytes);
  material.colorNode = saved;
  assert.equal(f.owner.compile(material, object, context), second, 'failed replacement preserves the prior cache entry');
  f.owner.release(first);
  material.colorNode = N.vec3(.125, .25, .5);
  const replaced = f.owner.compile(material, object, context);
  assert.notEqual(replaced.fragment, second.fragment);
  assert.equal(f.owner.diagnostics.programs, 1);
  assert.equal(f.owner.diagnostics.shaderBytes, 2 * (replaced.vertex.length + replaced.fragment.length));
  material.dispose();
  assert.equal(f.owner.diagnostics.programs, 0); assert.equal(f.owner.diagnostics.shaderBytes, 0);
});

test('native shader source interning distinguishes either stage and leaves same-pair replacements charged', t => {
  const f = rig(t), pairBytes = d => 2 * (d.vertex.length + d.fragment.length);
  f.material.positionNode = N.positionLocal; f.material.colorNode = N.vec3(.125, .25, .5);
  const first = f.compile(); f.material.needsUpdate = true;
  const replacement = f.compile();
  assert.notEqual(first, replacement); assert.equal(first.vertex, replacement.vertex); assert.equal(first.fragment, replacement.fragment);
  assert.equal(f.owner.diagnostics.programs, 1); assert.equal(f.owner.diagnostics.shaderBytes, pairBytes(first));
  const material = f.material.clone(), object = new THREE.Mesh(new THREE.PlaneGeometry(), material);
  f.scene.add(object); f.scene.updateMatrixWorld();
  const context = {...f.context, object, material};
  material.positionNode = N.positionLocal.mul(2);
  const vertexVariant = f.owner.compile(material, object, context);
  assert.notEqual(vertexVariant.vertex, replacement.vertex); assert.equal(vertexVariant.fragment, replacement.fragment);
  assert.equal(f.owner.diagnostics.shaderBytes, pairBytes(replacement) + pairBytes(vertexVariant));
  material.colorNode = N.vec3(.75, .5, .25);
  const fragmentVariant = f.owner.compile(material, object, context);
  assert.equal(vertexVariant.vertex, fragmentVariant.vertex); assert.notEqual(vertexVariant.fragment, fragmentVariant.fragment);
  assert.equal(f.owner.diagnostics.shaderBytes, pairBytes(replacement) + pairBytes(fragmentVariant));
  object.geometry.dispose();
  assert.equal(f.owner.diagnostics.programs, 1); assert.equal(f.owner.diagnostics.shaderBytes, pairBytes(replacement));
  f.owner.dispose(); assert.equal(f.owner.diagnostics.shaderBytes, 0);
});

test('a constant-color scene override shares construction while retaining object bindings and queued draws', t => {
  const f = rig(t), a = f.object, b = new THREE.Mesh(new THREE.PlaneGeometry(), f.material);
  const material = f.scene.overrideMaterial = new THREE.MeshBasicNodeMaterial({
    colorNode: N.vec3(.25), blending: THREE.AdditiveBlending});
  t.after(() => { material.dispose(); a.geometry.dispose(); b.geometry.dispose(); });
  b.position.x = 7.125;
  f.scene.add(b); f.scene.updateMatrixWorld();
  const build = t.mock.method(THREE.WGSLNodeBuilder.prototype, 'build');
  function draw(object) {
    const context = {...f.context, object, material};
    const descriptor = f.owner.compile(material, object, context);
    return {descriptor, packet: f.owner.captureDraw(descriptor, context)};
  }
  const first = draw(a), second = draw(b);
  assert.equal(build.mock.callCount(), 1);
  assert.notEqual(first.descriptor.key, second.descriptor.key);
  assert.ok(!floats(first.packet.uniforms).includes(7.125));
  assert.ok(floats(second.packet.uniforms).includes(7.125));
  material.colorNode = N.vec3(.75); material.needsUpdate = true;
  const changed = draw(b);
  assert.notEqual(changed.descriptor.fragment, first.descriptor.fragment);
  assert.equal(draw(a).descriptor.fragment, changed.descriptor.fragment);
  assert.equal(build.mock.callCount(), 2);
  const tint = N.uniform(.625);
  material.colorNode = N.vec3(tint); material.needsUpdate = true;
  assert.ok(floats(draw(a).packet.uniforms).includes(.625));
  tint.value = .875;
  assert.ok(floats(draw(b).packet.uniforms).includes(.875));
  assert.equal(build.mock.callCount(), 4, 'a computed input is not a literal');
  assert.ok(floats(second.packet.uniforms).includes(7.125));
  material.dispose();
  assert.equal(f.owner.diagnostics.programs, 0);
});

for (const Type of [THREE.MeshToonNodeMaterial, THREE.MeshLambertNodeMaterial, THREE.MeshPhongNodeMaterial,
  THREE.MeshStandardNodeMaterial, THREE.MeshPhysicalNodeMaterial])
test(`retained ${Type.name} draws leave unrelated application getters alone`, t => {
  const {owner, object, context, renderer} = rig(t);
  const material = object.material = new Type({color: new THREE.Color(.125, .25, .375)});
  const lights = [new THREE.DirectionalLight()];
  Object.assign(context, {material, lights, sourceLightsNode: N.lights(lights), scenePMREM: null});
  const draw = () => {
    context.frameId = context.renderId = ++renderer.info.calls;
    const descriptor = owner.compile(material, object, context);
    const retained = owner.retainedHit;
    return {descriptor, retained, packet: owner.captureDraw(descriptor, {...context, retained})};
  };
  const cold = draw();
  assert.equal(draw().retained, true);
  // These names are valid inputs on other families. Adding an accessor after
  // setup must not select a different graph or invoke it on a retained draw.
  const reads = [], unrelated = ['applicationOnly', 'gradientMap', 'specularMap', 'matcap', 'clearcoatMap',
    'specularNode', 'shininessNode', 'roughnessNode', 'clearcoatNode', 'combine'].filter(key => !(key in material));
  for (const key of unrelated) Object.defineProperty(material, key, {
    enumerable: true, configurable: true, get() { reads.push(key); return key === 'applicationOnly' ? 1 : null; },
  });
  assert.equal(hasThreeNativeTexture(material, value => value?.isTexture, THREE), false);
  material.color.r = .875;
  const live = draw();
  assert.deepEqual(reads, []);
  assert.equal(live.retained, true);
  assert.equal(live.descriptor, cold.descriptor);
  assert.ok(floats(live.packet.uniforms).includes(.875));
  assert.ok(floats(cold.packet.uniforms).includes(.125));
  for (const key of unrelated) Object.defineProperty(material, key, {value: key === 'applicationOnly' ? 1 : null});
  material.side = THREE.DoubleSide;
  assert.equal(draw().retained, false);
  assert.equal(draw().retained, true);
  material.needsUpdate = true;
  assert.equal(draw().retained, false);
  assert.equal(draw().retained, true);
  lights.push(new THREE.AmbientLight());
  context.sourceLightsNode.setLights(lights);
  assert.equal(draw().retained, false);
  assert.equal(draw().retained, true);
  material.map = new THREE.DataTexture(new Uint8Array([255, 0, 0, 255]), 1, 1);
  if (material.isMeshStandardNodeMaterial) {
    assert.equal(owner.retained(material, object, context), false);
    material.needsUpdate = true;
  }
  assert.equal(draw().retained, false);
  material.map = null;
  if (material.isMeshStandardNodeMaterial) material.needsUpdate = true;
  draw();
  assert.equal(draw().retained, true);
  material.colorNode = N.color(0x0000ff);
  assert.equal(draw().retained, false);
  material.dispose();
  assert.equal(owner.retained(material, object, context), false);
});

for (const Type of [THREE.MeshToonNodeMaterial, THREE.MeshLambertNodeMaterial, THREE.MeshPhongNodeMaterial,
  THREE.MeshStandardNodeMaterial, THREE.MeshPhysicalNodeMaterial])
test(`retained ${Type.name} observes shader construction inputs only when the RenderObject rekeys`, t => {
  const {owner, object, context, renderer} = rig(t);
  const material = object.material = new Type({color: new THREE.Color(.125, .25, .375)});
  const lights = [new THREE.DirectionalLight()];
  Object.assign(context, {material, lights, sourceLightsNode: N.lights(lights), scenePMREM: null, sourceRenderContext: 'main'});
  const draw = () => {
    context.frameId = context.renderId = ++renderer.info.calls;
    const descriptor = owner.compile(material, object, context);
    const packet = owner.captureDraw(descriptor, {...context, retained: owner.retainedHit});
    return {descriptor, values: floats(packet.uniforms)};
  };
  const first = draw();
  const slots = ['colorNode', 'positionNode', 'opacityNode', 'aoNode', 'normalNode', 'receivedShadowNode',
    'map', 'emissiveMap', 'normalMap', 'lightMap', 'displacementMap', 'vertexColors', 'flatShading',
    'normalMapType', 'dithering', 'toneMapped', 'precision', 'shadowSide'];
  const initial = Object.getOwnPropertyDescriptors(material);
  for (const slot of slots) Object.defineProperty(material, slot, {
    configurable: true, get() { assert.fail('warm construction read of ' + slot); },
  });
  material.color.r = .875;
  assert.equal(owner.retained(material, object, context), true);
  const warm = draw();
  assert.equal(warm.descriptor, first.descriptor);
  assert.ok(warm.values.includes(.875));
  for (const slot of slots) Object.defineProperty(material, slot, initial[slot] ?? {writable: true, value: null});
  material.colorNode = N.color(0x0000ff);
  assert.equal(draw().descriptor, first.descriptor);
  material.needsUpdate = true;
  assert.notEqual(draw().descriptor.fragment, first.descriptor.fragment);
});

function ordinaryMapRig(t, Type, fromFixed = false) {
  const {owner, object, context, renderer} = rig(t);
  const material = object.material = new Type({color: new THREE.Color(.125, .25, .375)});
  const lights = [new THREE.DirectionalLight()];
  Object.assign(context, {material, lights, sourceLightsNode: N.lights(lights), scenePMREM: null,
    sourceRenderContext: 'main', sampledFromFixed: new WeakMap()});
  context.sampledFromFixed.set(material, fromFixed);
  const draw = (mesh = object) => {
    context.frameId = context.renderId = ++renderer.info.calls;
    context.object = mesh; context.material = mesh.material;
    const descriptor = owner.compile(mesh.material, mesh, context);
    const packet = owner.captureDraw(descriptor, {...context, retained: owner.retainedHit});
    return {descriptor, packet};
  };
  return {material, owner, object, context, renderer, draw};
}

for (const [Type, slot, used] of [
  [THREE.MeshBasicMaterial, 'alphaMap', true], [THREE.MeshBasicNodeMaterial, 'specularMap', false],
  [THREE.MeshStandardNodeMaterial, 'roughnessMap', true], [THREE.MeshPhysicalMaterial, 'iridescenceMap', false],
])
test(`a scoped ${Type.name} only requires a missing ${slot} if its graph reads that map`, t => {
  for (const alias of [false, true]) {
    const {material, draw} = ordinaryMapRig(t, Type);
    if (material.isMeshPhysicalMaterial) material.iridescence = .6;
    const image = material[slot] = dataTexture();
    if (alias) material.map = image;
    const first = draw();
    assert.equal(draw().descriptor, first.descriptor);
    material[slot] = null;
    if (used) assert.throws(draw, TypeError);
    else assert.equal(draw().descriptor, first.descriptor);
    material[slot] = image;
    assert.equal(draw().descriptor, first.descriptor);
    material[slot] = null;
    material.needsUpdate = true;
    assert.equal(draw().packet.textures.some(input => input.texture === image), alias);
  }
});

for (const Type of [THREE.MeshMatcapMaterial, THREE.MeshMatcapNodeMaterial])
test(`a scoped ${Type.name} keeps its cleared map selection until that draw is invalidated`, t => {
  const {material, object, draw} = ordinaryMapRig(t, Type);
  const original = material.matcap = dataTexture();
  const first = draw();
  material.matcap = null;
  material.needsUpdate = true;
  const cleared = draw();
  assert.ok(!cleared.packet.textures.some(input => input.texture === original));
  const replacement = material.matcap = dataTexture();
  const warm = draw();
  assert.equal(warm.descriptor, cleared.descriptor);
  assert.ok(!warm.packet.textures.some(input => input.texture === replacement));
  const companion = draw(new THREE.Mesh(object.geometry, material));
  assert.ok(companion.packet.textures.some(input => input.texture === replacement));
  assert.equal(draw().descriptor, cleared.descriptor);
  material.needsUpdate = true;
  assert.ok(draw().packet.textures.some(input => input.texture === replacement));
  assert.ok(first.packet.textures.some(input => input.texture === original));
});

for (const Type of [THREE.MeshToonNodeMaterial, THREE.MeshLambertNodeMaterial, THREE.MeshPhongNodeMaterial])
test(`a second plain ${Type.name} mesh uses the admitted graph with its own uniforms`, t => {
  const {object, context, draw} = ordinaryMapRig(t, Type);
  const other = new THREE.Mesh(object.geometry.clone(), new Type({color: new THREE.Color(.875, .625, .375)}));
  other.position.x = 7.125;
  other.updateMatrixWorld();
  const build = t.mock.method(THREE.WGSLNodeBuilder.prototype, 'build');
  const first = draw();
  const visits = t.mock.method(build.mock.calls[0].this.nodes, Symbol.iterator);
  const second = draw(other);
  assert.equal(build.mock.callCount(), 1);
  assert.equal(visits.mock.callCount(), 0);
  assert.notEqual(second.descriptor, first.descriptor);
  assert.ok(floats(second.packet.uniforms).includes(7.125));
  assert.ok(floats(second.packet.uniforms).includes(.875));
  assert.ok(!floats(first.packet.uniforms).includes(7.125));
  assert.ok(floats(first.packet.uniforms).includes(.125));
  context.lights.push(new THREE.AmbientLight());
  context.sourceLightsNode.setLights(context.lights);
  draw(other);
  assert.equal(build.mock.callCount(), 2);
});

for (const Type of [THREE.MeshPhongNodeMaterial, THREE.MeshStandardNodeMaterial])
for (const linear of [false, true])
test(`a plain ${Type.name} reuses stable map slots and rechecks aliases (linear ${linear})`, t => {
  const {owner, material, renderer, draw} = ordinaryMapRig(t, Type);
  renderer.backend.isWebGPUBackend = true;
  const a = material.map = dataTexture({linear}), b = material.normalMap = dataTexture({linear});
  if (material.isMeshStandardNodeMaterial) material.roughnessMap = material.metalnessMap = b;
  const uses = ({packet}, image) => packet.textures.some(input => input.isSampledTexture && input.texture === image);
  const first = draw();
  const samples = t.mock.method(renderer.backend.utils, 'getTextureSampleData');
  assert.equal(draw().descriptor, first.descriptor);
  assert.equal(owner.retainedHit, true);
  assert.equal(samples.mock.callCount(), 0);
  material.normalMap = a;
  if (material.isMeshStandardNodeMaterial) material.roughnessMap = material.metalnessMap = a;
  const merged = draw();
  assert.equal(merged.descriptor, first.descriptor);
  assert.equal(uses(merged, b), false);
  assert.equal(draw().descriptor, first.descriptor);
  assert.equal(owner.retainedHit, true);
  material.normalMap = b;
  b.needsUpdate = true;
  if (material.isMeshStandardNodeMaterial) {
    // r186's shared second binding follows metalnessMap, even when a
    // normal or roughness reference that shared it at setup splits off.
    assert.equal(uses(draw(), b), false);
    material.roughnessMap = b;
    assert.equal(uses(draw(), b), false);
    material.roughnessMap = a;
    material.metalnessMap = b;
  }
  assert.ok(uses(draw(), b));
  assert.ok(uses(draw(), b));
  assert.equal(owner.retainedHit, true);
  assert.ok(uses(first, b));
  assert.equal(uses(merged, b), false);
  material.normalMap = new THREE.DepthTexture(2, 2);
  assert.throws(draw, {code: 'THREE_NODE_PROGRAM_CHANGED'});
});

for (const Type of [THREE.MeshMatcapMaterial, THREE.MeshPhongNodeMaterial, THREE.MeshStandardNodeMaterial])
test(`a scoped ${Type.name} selects the normal map mode per program, even across uploads`, t => {
  const {material, object, draw} = ordinaryMapRig(t, Type);
  material.normalMap = dataTexture();
  const tangent = draw().descriptor;
  material.normalMapType = THREE.ObjectSpaceNormalMap;
  assert.equal(draw().descriptor, tangent);
  material.normalMap.needsUpdate = true;
  assert.equal(draw().descriptor, tangent);
  const fresh = draw(new THREE.Mesh(object.geometry, material)).descriptor;
  assert.ok(fresh.fragment !== tangent.fragment);
  assert.equal(draw().descriptor, tangent);
  material.needsUpdate = true;
  const current = draw().descriptor;
  assert.equal(current.fragment, fresh.fragment);
  material.normalMapType = THREE.TangentSpaceNormalMap;
  assert.equal(draw().descriptor, current);
  material.normalMap = null;
  material.needsUpdate = true;
  const empty = draw().descriptor;
  material.normalMapType = THREE.ObjectSpaceNormalMap;
  assert.equal(draw().descriptor, empty);
});

for (const Type of [THREE.MeshBasicMaterial, THREE.MeshBasicNodeMaterial, THREE.MeshPhongNodeMaterial,
  THREE.MeshStandardMaterial, THREE.MeshStandardNodeMaterial, THREE.MeshPhysicalMaterial, THREE.MeshPhysicalNodeMaterial])
for (const linear of [false, true])
test(`a shared ${Type.name} retains ${linear ? 'linear samples' : 'nearest loads'} with a different map per material`, t => {
  const {material, object, owner, renderer, draw} = ordinaryMapRig(t, Type);
  renderer.backend.isWebGPUBackend = true;
  const a = material.map = dataTexture({linear}), b = dataTexture({linear});
  const other = new THREE.Mesh(object.geometry, new Type({map: b}));
  const first = draw(), second = draw(other);
  assert.equal(second.descriptor.fragment, first.descriptor.fragment);
  const mapOf = ({packet}) => packet.textures.find(input =>
    input.isSampledTexture && (input.texture === a || input.texture === b))?.texture;
  const check = (mesh, image) => {
    const current = draw(mesh);
    assert.equal(owner.retainedHit, true);
    assert.equal(mapOf(current), image);
  };
  check(object, a);
  check(other, b);
  b.needsUpdate = true;
  check(other, b);
  other.material.map = a;
  check(other, a);
  assert.equal(mapOf(first), a);
  assert.equal(mapOf(second), b);
  other.material.map = new THREE.DepthTexture(2, 2);
  assert.throws(() => draw(other), {code: 'THREE_NODE_PROGRAM_CHANGED'});
  other.material.dispose();
  check(object, a);
});

for (const Type of [THREE.MeshBasicMaterial, THREE.MeshPhongNodeMaterial, THREE.MeshStandardNodeMaterial])
test(`a scoped ${Type.name} exchanges nearest and linear maps before the sampler key changes`, t => {
  for (const linear of [false, true]) {
    const {material, renderer, draw} = ordinaryMapRig(t, Type);
    renderer.backend.isWebGPUBackend = true;
    const check = ({packet}, image, sampler) => {
      const uses = packet.textures.filter(input => input.texture === image);
      assert.ok(uses.some(input => input.isSampledTexture));
      assert.equal(uses.some(input => input.isSampler && !input.isSampledTexture), sampler);
    };
    const first = material.map = dataTexture({linear});
    const cold = draw();
    check(cold, first, linear);
    const next = material.map = dataTexture({linear: !linear});
    next.needsUpdate = true;
    const exchanged = draw();
    assert.equal(exchanged.descriptor, cold.descriptor);
    check(exchanged, next, linear);
    check(draw(), next, linear);
    material.needsUpdate = true;
    const rebuilt = draw();
    assert.notEqual(rebuilt.descriptor, cold.descriptor);
    check(rebuilt, next, !linear);
    check(cold, first, linear);
  }
});

for (const Type of [THREE.MeshBasicMaterial, THREE.MeshStandardNodeMaterial])
test(`a scoped ${Type.name} can exchange R8, RG8 and RGBA8 maps with one sampled layout`, t => {
  for (const linear of [false, true]) {
    const {material, draw} = ordinaryMapRig(t, Type);
    const original = material.map = dataTexture({linear});
    original.colorSpace = THREE.SRGBColorSpace;
    original.needsUpdate = true;
    const first = draw();
    for (const [format, channels] of [[THREE.RedFormat, 1], [THREE.RGFormat, 2], [THREE.RGBAFormat, 4]]) {
      const next = material.map = new THREE.DataTexture(new Uint8Array(4 * channels), 2, 2, format);
      if (linear) next.minFilter = next.magFilter = THREE.LinearFilter;
      next.needsUpdate = true;
      const current = draw();
      assert.equal(current.descriptor, first.descriptor);
      assert.ok(current.packet.textures.some(input => input.isSampledTexture && input.texture === next));
      material.needsUpdate = true;
      assert.equal(draw().descriptor, first.descriptor);
    }
    assert.ok(first.packet.textures.some(input => input.isSampledTexture && input.texture === original));
    // The rig has no float32-filterable support. These views cannot use
    // the previous float binding even with an unchanged sampler key.
    material.map = dataTexture({linear, type: THREE.FloatType});
    assert.throws(draw, {code: 'THREE_NODE_PROGRAM_CHANGED'});
    material.map = new THREE.DepthTexture(2, 2);
    assert.throws(draw, {code: 'THREE_NODE_PROGRAM_CHANGED'});
    material.map = new THREE.DataTexture(new Uint32Array(4), 2, 2, THREE.RedIntegerFormat, THREE.UnsignedIntType);
    assert.throws(draw, {code: 'THREE_NODE_PROGRAM_TEXTURE'});
  }
});

for (const Type of [THREE.MeshBasicMaterial, THREE.MeshBasicNodeMaterial, THREE.MeshStandardMaterial, THREE.MeshStandardNodeMaterial])
test(`a scoped ${Type.name} samples the current RGBA8 color space without changing the shader`, t => {
  for (const linear of [false, true]) {
    const {material, draw} = ordinaryMapRig(t, Type);
    const original = material.map = dataTexture({linear});
    const first = draw();
    for (const colorSpace of [THREE.SRGBColorSpace, THREE.LinearSRGBColorSpace, THREE.NoColorSpace]) {
      const next = material.map = dataTexture({linear});
      next.colorSpace = colorSpace;
      next.needsUpdate = true;
      const current = draw();
      assert.equal(current.descriptor, first.descriptor);
      assert.ok(current.packet.textures.some(input => input.texture === next));
      assert.ok(first.packet.textures.some(input => input.texture === original));
      material.needsUpdate = true;
      assert.equal(draw().descriptor, first.descriptor);
    }
    material.map = dataTexture({linear});
    material.map.colorSpace = 'unknown-transfer';
    assert.throws(draw, {code: 'THREE_NODE_PROGRAM_CHANGED'});
  }
});

for (const Type of [THREE.MeshBasicNodeMaterial, THREE.MeshMatcapNodeMaterial, THREE.MeshToonNodeMaterial,
  THREE.MeshPhongNodeMaterial, THREE.MeshLambertNodeMaterial, THREE.MeshBasicMaterial, THREE.MeshMatcapMaterial,
  THREE.MeshToonMaterial, THREE.MeshPhongMaterial, THREE.MeshLambertMaterial])
test(`a scoped ${Type.name} retains the selected UV channel while its color texture stays live`, t => {
  const {material, object, owner, draw} = ordinaryMapRig(t, Type);
  object.geometry.setAttribute('uv1', object.geometry.getAttribute('uv').clone());
  const first = material.map = dataTexture();
  const cold = draw();
  assert.ok(cold.descriptor.attributes.some(input => input.name === 'uv'));
  assert.equal(draw().descriptor, cold.descriptor);
  assert.equal(owner.retainedHit, true);
  first.channel = 1;
  first.needsUpdate = true;
  assert.equal(draw().descriptor, cold.descriptor);
  const next = material.map = dataTexture();
  next.channel = 1;
  material.needsUpdate = true;
  const swapped = draw();
  assert.equal(swapped.descriptor, cold.descriptor);
  assert.ok(swapped.packet.textures.some(input => input.texture === next));
  assert.ok(cold.packet.textures.some(input => input.texture === first));
  material.alphaTest = .5;
  const changed = draw();
  assert.ok(changed.descriptor.attributes.some(input => input.name === 'uv1'));
  assert.ok(!changed.descriptor.attributes.some(input => input.name === 'uv'));
});

for (const Type of [THREE.MeshBasicNodeMaterial, THREE.MeshBasicMaterial, THREE.MeshMatcapNodeMaterial, THREE.MeshMatcapMaterial])
test(`a warm ${Type.name} waits for the first map update before sampling`, t => {
  const {material, draw} = ordinaryMapRig(t, Type);
  const first = draw(), map = material.map = dataTexture();
  const warm = draw();
  assert.equal(warm.descriptor, first.descriptor);
  assert.ok(!warm.packet.textures.some(input => input.texture === map));
  material.needsUpdate = true;
  assert.ok(draw().packet.textures.some(input => input.texture === map));
});

for (const Type of [THREE.MeshToonNodeMaterial, THREE.MeshLambertNodeMaterial, THREE.MeshPhongNodeMaterial,
  THREE.MeshToonMaterial, THREE.MeshLambertMaterial, THREE.MeshPhongMaterial])
test(`a scoped ${Type.name} keeps its shared map binding until the shader key changes`, t => {
  const {material, object, draw} = ordinaryMapRig(t, Type);
  const first = material.map = material.emissiveMap = dataTexture();
  const cold = draw();
  const second = material.emissiveMap = dataTexture();
  const split = draw();
  assert.equal(split.descriptor, cold.descriptor);
  assert.ok(!split.packet.textures.some(input => input.texture === second));
  // Scene discovery stops after its first sampled material. A second
  // material with the same program key still inherits that builder.
  const companion = new Type({map: second, emissiveMap: first});
  const other = draw(new THREE.Mesh(object.geometry, companion));
  assert.equal(other.descriptor.fragment, cold.descriptor.fragment);
  assert.ok(other.packet.textures.some(input => input.texture === second));
  assert.ok(!other.packet.textures.some(input => input.texture === first));
  material.map = second;
  material.emissiveMap = first;
  material.needsUpdate = true; // The slot names and types still produce the same source key.
  const swapped = draw();
  assert.equal(swapped.descriptor, cold.descriptor);
  assert.ok(swapped.packet.textures.some(input => input.texture === second));
  assert.ok(!swapped.packet.textures.some(input => input.texture === first));
  assert.ok(cold.packet.textures.some(input => input.texture === first));
  material.alphaTest = .5;
  const fresh = draw();
  assert.notEqual(fresh.descriptor, cold.descriptor);
  assert.ok(fresh.packet.textures.some(input => input.texture === first));
  assert.ok(fresh.packet.textures.some(input => input.texture === second));
});

for (const Type of [THREE.MeshToonNodeMaterial, THREE.MeshLambertNodeMaterial, THREE.MeshPhongNodeMaterial,
  THREE.MeshStandardNodeMaterial, THREE.MeshPhysicalNodeMaterial, THREE.MeshToonMaterial, THREE.MeshLambertMaterial,
  THREE.MeshPhongMaterial, THREE.MeshStandardMaterial, THREE.MeshPhysicalMaterial])
for (const fromFixed of [false, true])
test(`a warm ${Type.name} retains each shader until the first map update (fixed handoff ${fromFixed})`, t => {
  const {material, owner, object, context, draw} = ordinaryMapRig(t, Type, fromFixed);
  const first = draw();
  assert.equal(draw().descriptor, first.descriptor);
  // Direct draws exercise a nearest textureLoad without a sampler. The
  // fixed handoff exercises an ordinary filtered textureSample binding.
  const map = material.map = dataTexture({linear: fromFixed});
  map.needsUpdate = true;
  material.color.r = .875;
  const warm = draw();
  assert.equal(warm.descriptor, first.descriptor);
  assert.ok(!warm.packet.textures.some(input => input.texture === map));
  assert.ok(floats(warm.packet.uniforms).includes(.875));
  assert.ok(floats(first.packet.uniforms).includes(.125));
  // New RenderObjects sharing this material already see the live map.
  const other = new THREE.Mesh(object.geometry, material);
  assert.ok(draw(other).packet.textures.some(input => input.texture === map));
  assert.equal(draw().descriptor, first.descriptor);
  material.needsUpdate = true;
  const mapped = draw();
  assert.notEqual(mapped.descriptor, first.descriptor);
  assert.ok(mapped.packet.textures.some(input => input.texture === map));
  // Keep the selected color binding live while the second slot is absent
  // from the compiled shader. Both meshes keep their own construction.
  const emissive = material.emissiveMap = dataTexture();
  assert.ok(!draw().packet.textures.some(input => input.texture === emissive));
  const replacement = material.map = dataTexture({linear: fromFixed});
  replacement.needsUpdate = true;
  const swapped = draw();
  assert.ok(swapped.packet.textures.some(input => input.texture === replacement));
  assert.ok(!swapped.packet.textures.some(input => input.texture === emissive));
  assert.ok(mapped.packet.textures.some(input => input.texture === map));
  material.needsUpdate = true;
  const both = draw();
  assert.ok(both.packet.textures.some(input => input.texture === replacement));
  assert.ok(both.packet.textures.some(input => input.texture === emissive));
  material.emissiveMap = null;
  material.map = null;
  material.needsUpdate = true;
  const bare = draw();
  assert.ok(!bare.packet.textures.some(input => input.texture === replacement));
  material.emissive.g = .625;
  material.emissiveMap = map;
  const glow = draw();
  assert.ok(glow.descriptor === bare.descriptor);
  assert.ok(!glow.packet.textures.some(input => input.texture === map));
  assert.ok(floats(glow.packet.uniforms).includes(.625));
  material.needsUpdate = true;
  assert.ok(draw().packet.textures.some(input => input.texture === map));
  material.dispose();
  assert.equal(owner.retained(material, object, context), false);
});

test('4000 H1-shaped Toon objects fit the existing shader budget without sharing material state', t => {
  const f = rig(t), light = new THREE.DirectionalLight(0xffffff, 3);
  light.position.set(1, 2, 3); f.scene.add(light); f.scene.updateMatrixWorld();
  const geometries = [new THREE.BoxGeometry(), new THREE.PlaneGeometry(), new THREE.SphereGeometry(1, 8, 6)];
  const descriptors = [], objects = [], materials = [];
  t.after(() => { for (const geometry of geometries) geometry.dispose(); for (const material of materials) material.dispose(); });
  for (let i = 0; i < 4000; i++) {
    const material = new THREE.MeshToonNodeMaterial({color: new THREE.Color(i / 4000, .25, 1 - i / 4000)});
    const object = new THREE.Mesh(geometries[i % geometries.length], material);
    object.position.x = i % 20; object.updateMatrixWorld();
    descriptors.push(f.owner.compile(material, object, {...f.context, material, object, lights: [light]}));
    materials.push(material); objects.push(object);
  }
  const first = descriptors[0], last = descriptors.at(-1);
  assert.equal(f.owner.diagnostics.programs, 4000); assert.equal(f.owner.diagnostics.maxShaderBytes, 16 * 1024 * 1024);
  assert.equal(new Set(descriptors.map(d => d.key)).size, 4000);
  assert.ok(descriptors.every(d => d.vertex === first.vertex && d.fragment === first.fragment));
  assert.equal(f.owner.diagnostics.shaderBytes, 2 * (first.vertex.length + first.fragment.length));
  const a = f.owner.captureDraw(first, {...f.context, object: objects[0], material: materials[0], lights: [light]});
  const b = f.owner.captureDraw(last, {...f.context, object: objects.at(-1), material: materials.at(-1), lights: [light]});
  assert.notDeepEqual(a.uniforms, b.uniforms, 'H1 colors remain per-object values');
  f.owner.dispose(); assert.equal(f.owner.diagnostics.programs, 0); assert.equal(f.owner.diagnostics.shaderBytes, 0);
});

for (const width of [3, 4]) for (const inferred of [false, true]) for (const deferred of [false, true])
test(`public mat${width} attribute columns preserve source WGSL and queued uploads inferred=${inferred} deferred=${deferred}`, t => {
  const f = rig(t), stride = width * width;
  const initial = Array.from({length: 4 * stride}, (_, index) => index / 128 - .25), array = new Float32Array(initial);
  const wrapper = new THREE.BufferAttribute(array, stride);
  wrapper.addUpdateRange(0, width); wrapper.needsUpdate = true;
  let matrix;
  const graph = () => {
    matrix ??= inferred ? N.bufferAttribute(wrapper) : N.bufferAttribute(wrapper, `mat${width}`);
    return width === 3 ? matrix.mul(N.positionLocal) : matrix.mul(N.vec4(N.positionLocal, 1)).xyz;
  };
  f.material.positionNode = deferred ? N.Fn(graph)() : graph();
  const descriptor = f.compile(), source = new THREE.WGSLNodeBuilder(f.object, f.renderer);
  source.scene = f.scene; source.camera = f.camera; source.build();
  assert.equal(descriptor.vertex, source.vertexShader); assert.equal(descriptor.fragment, source.fragmentShader);
  assert.match(descriptor.vertex, new RegExp(`mat${width}x${width}<f32>`));
  const view = f.owner.geometry(descriptor);
  const inputs = descriptor.attributes.filter(input => !f.object.geometry.attributes[input.name]);
  assert.equal(inputs.length, width);
  const columns = inputs.map(input => view.attributes[input.name]);
  assert.deepEqual(columns.map(column => column.offset), Array.from({length: width}, (_, index) => index * width));
  assert.equal(new Set(columns.map(column => column.data)).size, 1);
  assert.equal(columns[0].data.stride, stride);
  const sourceOwner = matrix.node.nodes[0].attribute.data;
  assert.ok(matrix.node.nodes.every(column => column.attribute.data === sourceOwner));
  assert.notEqual(columns[0].data, sourceOwner); assert.equal(sourceOwner.array, array);
  assert.equal(f.owner.attributeBytes(descriptor), array.byteLength, 'matrix columns share one private upload history');
  const capture = renderId => f.owner.captureDraw(descriptor, {...f.context, renderId});
  const first = capture(1); first.attributes.install();
  assert.deepEqual([...columns[0].data.array], initial);
  const device = geometryDevice(), gpu = createGpuProgramGeometry(device, view, descriptor.attributes, {attributeTypes: 'webgpu'});
  t.after(() => gpu.dispose());
  const snapshot = programGeometrySnapshot(gpu, device);
  const sourceColumns = new Map(inputs.map((input, index) => [input.name, matrix.node.nodes[index].attribute]));
  const expectedLayouts = new SourceWebGPUAttributeUtils(null).createShaderVertexBuffers({getAttributes: () =>
    descriptor.attributes.map(input => sourceColumns.get(input.name) ?? f.object.geometry.attributes[input.name])});
  assert.deepEqual(snapshot.layouts, expectedLayouts);
  const slot = snapshot.layouts.findIndex(layout => layout.attributes.some(input => input.shaderLocation === inputs[0].location));
  assert.deepEqual([...new Float32Array(snapshot.vertexBuffers[slot].data)], initial);
  assert.deepEqual(wrapper.updateRanges, [{start: 0, count: width}], 'source matrix conversion never consumes the wrapper ranges');
  array.fill(.875); wrapper.needsUpdate = true;
  const stale = capture(2); stale.attributes.install();
  assert.deepEqual([...columns[0].data.array], initial,
    'marking the original matrix wrapper does not mark its source-created interleaved owner');
  sourceOwner.addUpdateRange(width, width); sourceOwner.needsUpdate = true;
  const current = capture(3); current.attributes.install();
  const expected = initial.slice(); expected.fill(.875, width, width * 2);
  assert.deepEqual([...columns[0].data.array], expected);
  assert.deepEqual(sourceOwner.updateRanges, []);
  assert.deepEqual(wrapper.updateRanges, [{start: 0, count: width}]);
  first.attributes.install(); assert.deepEqual([...columns[0].data.array], initial);
  current.attributes.install(); assert.deepEqual([...columns[0].data.array], expected);
  assert.equal(wrapper.array, array); assert.equal(wrapper.itemSize, stride);
});

for (const width of [3, 4]) test(`public mat${width} wrappers retain one source array owner across aliases and recompilation`, t => {
  const f = rig(t), stride = width * width, array = new Float32Array(4 * stride).fill(.25);
  const left = new THREE.BufferAttribute(array, stride), right = new THREE.BufferAttribute(array, stride);
  const position = N.bufferAttribute(left), color = N.bufferAttribute(right);
  f.material.positionNode = width === 3 ? position.mul(N.positionLocal) : position.mul(N.vec4(N.positionLocal, 1)).xyz;
  f.material.colorNode = width === 3 ? color.mul(N.vec3(.25)) : color.mul(N.vec4(.25)).xyz;
  const descriptor = f.compile(), sourceOwner = position.node.nodes[0].attribute.data;
  assert.equal(color.node.nodes[0].attribute.data, sourceOwner);
  assert.equal(f.owner.attributeBytes(descriptor), array.byteLength);
  const first = f.owner.captureDraw(descriptor, f.context); first.attributes.install();
  array.fill(.875); f.material.opacityNode = N.uniform(.75);
  const replacement = f.compile(); assert.notEqual(replacement, descriptor);
  const next = f.owner.captureDraw(replacement, {...f.context, renderId: 2}); next.attributes.install();
  const view = f.owner.geometry(replacement);
  for (const input of replacement.attributes.filter(input => !f.object.geometry.attributes[input.name]))
    assert.deepEqual([...view.attributes[input.name].data.array], Array(array.length).fill(.25));
  assert.equal(f.owner.attributeBytes(replacement), array.byteLength);
  sourceOwner.needsUpdate = true;
  const updated = f.owner.captureDraw(replacement, {...f.context, renderId: 3}); updated.attributes.install();
  for (const input of replacement.attributes.filter(input => !f.object.geometry.attributes[input.name]))
    assert.deepEqual([...view.attributes[input.name].data.array], Array(array.length).fill(.875));
});

test('public matrix attribute wrappers retain the source-derived flags and callback upload boundary', t => {
  const f = rig(t), wrapper = new THREE.BufferAttribute(new Float32Array(36).fill(.25), 9, true);
  wrapper.gpuType = THREE.IntType; wrapper.setUsage(THREE.DynamicDrawUsage);
  const matrix = N.bufferAttribute(wrapper), gain = N.uniform(1);
  let sourceOwner, before = 0, current = 0;
  gain.updateBeforeType = 'object';
  gain.updateBefore = () => { before++; sourceOwner.array.fill(.5); sourceOwner.needsUpdate = true; };
  gain.updateType = 'object';
  gain.update = () => { current++; sourceOwner.array.fill(.75); sourceOwner.needsUpdate = true; };
  f.material.positionNode = matrix.mul(N.positionLocal).mul(gain);
  const descriptor = f.compile(); sourceOwner = matrix.node.nodes[0].attribute.data;
  assert.equal(sourceOwner.usage, THREE.StaticDrawUsage, 'matrix conversion retains its own source usage');
  assert.ok(matrix.node.nodes.every(column => column.attribute.normalized === false));
  const draw = f.owner.captureDraw(descriptor, f.context); draw.attributes.install();
  assert.equal(before, 1); assert.equal(current, 1);
  const input = descriptor.attributes.find(input => !f.object.geometry.attributes[input.name]);
  assert.deepEqual([...f.owner.geometry(descriptor).attributes[input.name].data.array], Array(36).fill(.5));
  assert.deepEqual([...wrapper.array], Array(36).fill(.75));
});

test('public matrix attributes reject unsupported layouts and replaced arrays before update callbacks', t => {
  const invalid = [[new Uint32Array(36), 9], [new Float32Array(35), 9],
    [new Float32Array(new ArrayBuffer(144, {maxByteLength: 288})), 9]];
  if (typeof SharedArrayBuffer === 'function') invalid.push([new Float32Array(new SharedArrayBuffer(144)), 9]);
  for (const [array, stride] of invalid) {
    const f = rig(t), wrapper = new THREE.BufferAttribute(array, stride), matrix = N.bufferAttribute(wrapper);
    let updates = 0;
    f.material.positionNode = matrix.mul(N.positionLocal).mul(N.uniform(1).onObjectUpdate(() => { updates++; return 1; }));
    assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_ATTRIBUTE'}); assert.equal(updates, 0);
  }
  const f = rig(t), wrapper = new THREE.BufferAttribute(new Float32Array(36), 9), matrix = N.bufferAttribute(wrapper);
  let updates = 0;
  f.material.positionNode = matrix.mul(N.positionLocal).mul(N.uniform(1).onObjectUpdate(() => { updates++; return 1; }));
  const descriptor = f.compile(); wrapper.array = new Float32Array(36);
  assert.throws(() => f.owner.captureDraw(descriptor, f.context), {code: 'THREE_NODE_PROGRAM_ATTRIBUTE'});
  assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_ATTRIBUTE'}); assert.equal(updates, 0);
});
test('shared shadow material keeps per-caster packets across source alphaTest transitions', t => {
  const f = rig(t), material = new THREE.NodeMaterial();
  material.colorNode = N.vec4(0, 0, 0, 1);
  material.isShadowPassMaterial = true;
  material.blending = THREE.NoBlending;
  material.fog = false;
  const opaque = f.object, cutout = new THREE.Mesh(opaque.geometry, new THREE.MeshStandardMaterial({alphaTest: .5}));
  const draw = object => {
    f.renderer._currentSourceMaterial = object.material;
    material.alphaTest = object.material.alphaTest;
    return f.owner.compile(material, object, {...f.context, object, material});
  };
  const a = draw(opaque), b = draw(cutout);
  assert.doesNotMatch(a.fragment, /discard/);
  assert.match(b.fragment, /discard/);
  for (const [object, descriptor] of [[opaque, a], [cutout, b], [opaque, a]]) {
    assert.equal(draw(object), descriptor);
    assert.equal(f.owner.retainedHit, true);
  }
  cutout.material.alphaTest = 0;
  const changed = draw(cutout);
  assert.equal(f.owner.retainedHit, false);
  assert.doesNotMatch(changed.fragment, /discard/);
  material.toneMapped = !material.toneMapped;
  material.needsUpdate = true;
  assert.notEqual(draw(opaque), a);
});

for (const override of ['shadow', 'scene'])
test(`a ${override} override whose alphaTest crosses zero and back between draws keeps each draw program`, t => {
  // r186 copies each caster's alphaTest onto the shared override and does not
  // restore it, so the override's version moves on every cutout/opaque
  // transition. RenderObjects keeps each object's builder while its material
  // cache key is unchanged; so must the native owner.
  const f = rig(t), material = f.material;
  if (override === 'shadow') material.isShadowPassMaterial = true; else f.scene.overrideMaterial = material;
  const cutout = new THREE.Mesh(new THREE.PlaneGeometry(), material);
  f.scene.add(cutout); cutout.updateMatrixWorld();
  const cutoutContext = {...f.context, object: cutout};
  const draw = (object, context, alphaTest) => { material.alphaTest = alphaTest; return f.owner.compile(material, object, context); };
  const plain = draw(f.object, f.context, 0), clipped = draw(cutout, cutoutContext, .5);
  assert.notEqual(plain, clipped);
  assert.match(clipped.fragment, /discard/);
  const versions = [];
  for (let pass = 0; pass < 6; pass++) {
    assert.equal(draw(f.object, f.context, 0), plain, `pass ${pass}: the opaque draw keeps its program`);
    assert.equal(draw(cutout, cutoutContext, .5), clipped, `pass ${pass}: the cutout draw keeps its program`);
    versions.push(material.version);
  }
  assert.ok(versions[5] - versions[0] >= 10, 'every pass moved the shared version');
  assert.equal(f.owner.diagnostics.programs, 2);
  // Real changes still rebuild: a different graph, and a property the source key reads.
  material.colorNode = N.vec3(1, 0, 0); material.needsUpdate = true;
  const regraphed = draw(f.object, f.context, 0);
  assert.notEqual(regraphed, plain);
  material.toneMapped = !material.toneMapped; material.needsUpdate = true;
  assert.notEqual(draw(f.object, f.context, 0), regraphed, 'a keyed material property rebuilds');
});
test('WebGL side swaps leave matching native transparent face programs warm and their uniforms live', t => {
  const {owner, renderer, object, context} = rig(t);
  const material = context.material = object.material = new THREE.MeshStandardMaterial({
    transparent: true, side: THREE.DoubleSide, roughness: .375, opacity: .8125,
  });
  const lights = [new THREE.DirectionalLight()];
  Object.assign(context, {lights, sourceLightsNode: N.lights(lights), sidePass: true});
  const draw = () => {
    context.frameId = context.renderId = ++renderer.info.calls;
    const faces = [];
    for (const side of [THREE.BackSide, THREE.FrontSide]) {
      context.passId = side === THREE.BackSide ? 'backSide' : null;
      material.side = side;
      const descriptor = owner.compile(material, object, context);
      const packet = owner.captureDraw(descriptor, {...context, retained: owner.retainedHit});
      assert.ok(floats(packet.uniforms).includes(material.opacity));
      faces.push(descriptor);
    }
    material.side = THREE.DoubleSide;
    return faces;
  };
  const first = draw();
  assert.notEqual(first[0], first[1]);
  for (const side of [THREE.BackSide, THREE.FrontSide]) {
    material.side = side; material.needsUpdate = true;
  }
  material.side = THREE.DoubleSide; material.opacity = .625;
  const next = draw();
  for (const i of [0, 1]) assert.equal(next[i], first[i]);
  material.needsUpdate = true;
  const again = draw();
  for (const i of [0, 1]) assert.equal(again[i], first[i]);
  // A camera change affects the graph without changing the material key.
  context.camera = new THREE.OrthographicCamera(-1, 1, 1, -1, .01, 100);
  material.needsUpdate = true;
  const ortho = draw();
  for (const i of [0, 1]) assert.notEqual(ortho[i], first[i]);
  material.toneMapped = !material.toneMapped; material.needsUpdate = true;
  const changed = draw();
  for (const i of [0, 1]) assert.notEqual(changed[i], ortho[i]);
  material.dispose();
  assert.equal(owner.diagnostics.programs, 0);
});

test('an ordinary material still rebuilds on every needsUpdate, even when restored', t => {
  const f = rig(t), d = f.compile();
  f.material.transparent = true; f.material.transparent = false; f.material.needsUpdate = true;
  assert.notEqual(f.compile(), d, 'application invalidations keep their rebuild');
});
test('native instanced SkinnedMesh compiles and captures both bone palette and instance matrices', t => {
  const f = skinnedRig(t, {Material: THREE.MeshStandardNodeMaterial});
  const count = 8;
  f.object.isInstancedMesh = true;
  f.object.instanceMatrix = new THREE.InstancedBufferAttribute(new Float32Array(count * 16), 16);
  f.object.count = count;
  const m = new THREE.Matrix4();
  for (let i = 0; i < count; i++) { m.makeTranslation(i * 2, 0, 0); m.toArray(f.object.instanceMatrix.array, i * 16); }
  const d = f.compile();
  assert.equal(d.instanceCapacity, count);
  assert.match(d.vertex, /skinIndex\s*:\s*vec4<u32>/);
  assert.match(d.vertex, /instance_index/);
  const captured = f.owner.captureDraw(d, f.context);
  assert.ok(captured.uniforms.length > 0);
  // Spoofed instanced SkinnedMesh without valid instanceMatrix still fails admission.
  const bad = skinnedRig(t, {Material: THREE.MeshStandardNodeMaterial});
  bad.object.isInstancedMesh = true;
  assert.throws(bad.compile, {code: 'THREE_NODE_PROGRAM_OBJECT'});
});
