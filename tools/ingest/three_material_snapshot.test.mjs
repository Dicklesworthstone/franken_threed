import test from 'node:test';
import assert from 'node:assert/strict';
import {runInNewContext} from 'node:vm';
import {rollup} from 'rollup';
import * as THREE from '../../upstream/three.js/build/three.core.js';
import {captureThreeDataMaps, captureThreeMaterialState} from './three_material_snapshot.mjs';
import {closeThreeNodeFreeSnapshot, hasThreeNodeProgram} from './three_node_program.mjs';

const sceneWith = (...materials) => {
  const scene = new THREE.Scene();
  for (const material of materials) scene.add(new THREE.Mesh(new THREE.BufferGeometry(), material));
  return scene;
};

const captureFixed = scene => captureThreeMaterialState(THREE, scene, {
  nodeFrame: {objects: new Set()}, closeNodeFree: closeThreeNodeFreeSnapshot,
}).materials;

test('a foreign decoded image enters the queued camera snapshot with its intrinsic extent', t => {
  const image = {naturalWidth: 2, naturalHeight: 3, complete: true, width: 18, height: 27};
  class LocalImage {
    get naturalWidth() { if (this !== image) throw new TypeError('not an image'); return 2; }
  }
  for (const [name, value] of Object.entries({HTMLImageElement: LocalImage, createImageBitmap() {assert.fail();}})) {
    const old = Object.getOwnPropertyDescriptor(globalThis, name);
    Object.defineProperty(globalThis, name, {configurable: true, value});
    t.after(() => {if (old) Object.defineProperty(globalThis, name, old); else delete globalThis[name];});
  }
  const map = new THREE.Texture(image), material = new THREE.MeshBasicMaterial({map});
  map.needsUpdate = true;
  const frame = captureThreeMaterialState(THREE, sceneWith(material));
  const nodes = {fixedGeometries: new Map([...frame.objects.keys()].map(object => [object, {}]))};
  const inputs = captureThreeDataMaps(THREE, frame, nodes, new Map(), 24, true);
  const {publication} = inputs.get(map);
  assert.deepEqual(publication.external, {kind: 'image', width: 2, height: 3});
  assert.equal(publication.input.data, image);
  assert.equal(publication.bytes, 24);
});

test('foreign DataTexture subviews freeze only the requested RGBA rows at camera capture', () => {
  const other = runInNewContext('({Uint8Array, Uint8ClampedArray, Uint16Array, Float32Array})');
  const map = new THREE.DataTexture(null, 1, 2), material = new THREE.MeshBasicMaterial({map});
  const frame = captureThreeMaterialState(THREE, sceneWith(material));
  const nodes = {fixedGeometries: new Map([...frame.objects.keys()].map(object => [object, {}]))};
  function capture(pixels, capacity = 64) {
    map.image.data = pixels;
    map.needsUpdate = true;
    return captureThreeDataMaps(THREE, frame, nodes, new Map(), capacity, true)?.get(map)?.publication;
  }
  for (const Type of [Uint8Array, Uint8ClampedArray, Uint16Array, Float32Array]) {
    map.type = Type === Float32Array ? THREE.FloatType : Type === Uint16Array ? THREE.HalfFloatType : THREE.UnsignedByteType;
    map.unpackAlignment = 8;
    const count = Math.max(4, 8 / Type.BYTES_PER_ELEMENT) + 4, bytes = count * Type.BYTES_PER_ELEMENT;
    const pixels = new other[Type.name](count + 8).subarray(2);
    Object.defineProperty(pixels, Symbol.toStringTag, {get() { assert.fail('read public tag'); }});
    Object.defineProperty(pixels, 'constructor', {get() { assert.fail('read public constructor'); }});
    pixels.fill(7); pixels[count - 1] = 19;
    assert.throws(() => capture(pixels, bytes - 1), {code: 'THREE_MATERIAL_SNAPSHOT_LIMIT'});
    const accepted = capture(pixels, bytes);
    pixels.fill(8);
    assert.equal(accepted.bytes, bytes);
    assert.deepEqual(accepted.input.data.data, new Type(count).fill(7).fill(19, count - 1));
    assert.equal(map.image.data, pixels);
  }
  map.type = THREE.UnsignedByteType;
  const invalid = runInNewContext(`[new Uint8Array(11), new Uint8Array(new SharedArrayBuffer(16)),
    new Uint8Array(new ArrayBuffer(16,{maxByteLength:32})), new Uint8Array(16),
    Object.defineProperty(new Uint16Array(16), Symbol.toStringTag, {value:'Uint8Array'})]`);
  structuredClone(invalid[3].buffer, {transfer: [invalid[3].buffer]});
  invalid.push(Object.setPrototypeOf(new Uint8Array(16), null),
    Object.defineProperty(new other.Uint8Array(16), 'buffer', {get() { assert.fail('read shadowed storage'); }}));
  for (const pixels of invalid) assert.equal(capture(pixels), undefined);
});

test('queued WebGL R and RG rows include unpack padding only between rows', () => {
  for (const [format, channels] of [[THREE.RedFormat, 1], [THREE.RGFormat, 2]]) {
    const pixels = new Uint8Array(32), map = new THREE.DataTexture(pixels, 3, 3, format);
    const frame = captureThreeMaterialState(THREE, sceneWith(new THREE.MeshBasicMaterial({map})));
    const nodes = {fixedGeometries: new Map([...frame.objects.keys()].map(object => [object, {}]))};
    const capture = bytes => captureThreeDataMaps(THREE, frame, nodes, new Map(), bytes, true);
    for (const alignment of [1, 2, 4, 8]) {
      map.unpackAlignment = alignment; map.needsUpdate = true;
      const row = 3 * channels, pitch = Math.ceil(row / alignment) * alignment;
      const bytes = 2 * pitch + row;
      pixels.fill(1); pixels[2 * pitch] = 23;
      assert.throws(() => capture(bytes - 1), {code: 'THREE_MATERIAL_SNAPSHOT_LIMIT'});
      const {publication} = capture(bytes).get(map);
      pixels.fill(9);
      assert.equal(publication.bytes, bytes);
      assert.equal(publication.input.data.data.length, bytes);
      assert.equal(publication.input.data.data[2 * pitch], 23);
    }
    map.addUpdateRange(0, 4); map.needsUpdate = true;
    assert.equal(capture(32), undefined);
    assert.equal(map.updateRanges.length, 1);
  }
});

test('fixed WebGPU copies avoid node scans without hiding new source slots', t => {
  const materials = [new THREE.MeshBasicMaterial(), new THREE.MeshStandardMaterial(),
    new THREE.MeshPhysicalMaterial(), new THREE.LineBasicMaterial()];
  const scene = sceneWith(...materials);
  const first = captureFixed(scene), copies = new Set(first.values()), keys = Object.keys;
  let scans = 0;
  t.mock.method(Object, 'keys', value => {
    if (copies.has(value)) scans++;
    return keys(value);
  });
  for (const material of materials) {
    const copy = first.get(material);
    assert.equal(hasThreeNodeProgram(copy), false);
    material.customNode = {};
    assert.equal(hasThreeNodeProgram(material), true);
    assert.equal(hasThreeNodeProgram(copy), false);
    assert.equal(hasThreeNodeProgram(captureFixed(scene).get(material)), true);
    delete material.customNode;
    assert.equal(hasThreeNodeProgram(material), false);
  }
  assert.equal(scans, 0);
});

test('a hidden or initially null node slot can become active on a copy', () => {
  for (const [initial, change] of [
    [{value: {}, enumerable: false}, {enumerable: true}],
    [{value: null, enumerable: true}, {value: {}}],
  ]) {
    const material = new THREE.MeshBasicMaterial();
    Object.defineProperty(material, 'customNode', {...initial, configurable: true});
    const copy = captureFixed(sceneWith(material)).get(material);
    assert.equal(hasThreeNodeProgram(copy), false);
    Object.defineProperty(copy, 'customNode', change);
    assert.equal(hasThreeNodeProgram(copy), true);
  }
});

test('copied node slots preserve getter order and short-circuiting', () => {
  const material = new THREE.MeshBasicMaterial(), scene = sceneWith(material);
  let reads = 0;
  Object.defineProperty(material, 'hiddenNode', {get() { assert.fail('hidden slot'); }});
  material.customNode = null;
  Object.defineProperty(material, 'nextNode', {enumerable: true, get() { return ++reads === 2 ? {} : null; }});
  const copy = captureFixed(scene).get(material);
  assert.equal(reads, 0);
  assert.equal(hasThreeNodeProgram(copy), false);
  assert.equal(hasThreeNodeProgram(copy), true);
  copy.customNode = {};
  assert.equal(hasThreeNodeProgram(copy), true);
  assert.equal(reads, 2);
});

test('an inherited material check can still publish a node on its receiver', () => {
  const material = new THREE.MeshBasicMaterial();
  delete material.isMaterial;
  class CustomMaterial extends THREE.MeshStandardMaterial {
    get transmission() { this.customNode = {}; return 0; }
  }
  Object.setPrototypeOf(material, Object.create(Object.getPrototypeOf(material), {
    isMaterial: {get() { this.customNode = {}; return true; }},
  }));
  const custom = new CustomMaterial();
  const materials = captureFixed(sceneWith(material, custom));
  assert.equal(hasThreeNodeProgram(materials.get(material)), true);
  const copy = materials.get(custom);
  assert.equal(hasThreeNodeProgram(copy), false);
  assert.equal(copy.transmission, 0);
  assert.equal(hasThreeNodeProgram(copy), true);
  assert.equal(Object.hasOwn(material, 'customNode'), false);
  assert.equal(Object.hasOwn(custom, 'customNode'), false);
});

test('material snapshots retain source identities and independent ordinary values', () => {
  const material = new THREE.MeshPhysicalMaterial({color: new THREE.Color(.125, .375, .625)});
  const map = new THREE.DataTexture(new Uint8Array(4), 1, 1);
  material.map = map;
  const scene = sceneWith(material, material), mesh = scene.children[0];
  const first = captureThreeMaterialState(THREE, scene);
  material.sheen = .5; material.color.setRGB(.875, .625, .375);
  const second = captureThreeMaterialState(THREE, scene);
  material.sheen = 0; material.color.setRGB(0, 0, 0); material.map = null;
  assert.equal(first.materials.size, 1);
  assert.equal(first.objects.get(mesh), material);
  assert.equal(first.materials.get(material).id, material.id);
  assert.equal(Object.getPrototypeOf(first.materials.get(material)), Object.getPrototypeOf(material));
  assert.deepEqual(first.materials.get(material).color.toArray(), [.125, .375, .625]);
  assert.deepEqual(second.materials.get(material).color.toArray(), [.875, .625, .375]);
  assert.equal(first.materials.get(material).sheen, 0);
  assert.equal(second.materials.get(material).sheen, .5);
  assert.equal(first.materials.get(material).map, map);
  assert.equal(second.materials.get(material).map, map);
  assert.equal(mesh.material, material);
  assert.ok(first.values > 0);
});

test('material arrays, override values and clipping planes retain their accepted selection', () => {
  const a = new THREE.MeshBasicMaterial(), b = new THREE.MeshPhongMaterial();
  const original = [a, b], scene = sceneWith(original);
  const override = new THREE.MeshBasicMaterial({color: 0x804020});
  const plane = new THREE.Plane(new THREE.Vector3(1, 0, 0), 2);
  a.clippingPlanes = [plane]; a.allowOverride = false;
  const captured = captureThreeMaterialState(THREE, scene, {overrideMaterial: override});
  original[0] = b; scene.children[0].material = override;
  a.allowOverride = true; plane.normal.set(0, 1, 0); plane.constant = 8; a.clippingPlanes.push(plane);
  override.color.setRGB(0, 0, 0);
  assert.deepEqual(captured.objects.get(scene.children[0]), [a, b]);
  const state = captured.materials.get(a);
  assert.equal(state.allowOverride, false);
  assert.equal(state.clippingPlanes.length, 1);
  assert.notEqual(state.clippingPlanes[0], plane);
  assert.deepEqual(state.clippingPlanes[0].normal.toArray(), [1, 0, 0]);
  assert.equal(state.clippingPlanes[0].constant, 2);
  assert.notDeepEqual(captured.materials.get(override).color.toArray(), [0, 0, 0]);
});

test('native packets and excluded objects are not recaptured or updated', () => {
  const a = new THREE.MeshBasicMaterial(), b = new THREE.MeshPhongMaterial();
  const scene = sceneWith(a, b);
  let gets = 0;
  Object.defineProperty(a, 'color', {get() { gets++; throw new Error('native material reread'); }, configurable: true});
  const frame = {objects: new Set([scene.children[0]]), excludedObjects: new Set([scene.children[1]])};
  assert.equal(captureThreeMaterialState(THREE, scene, {nodeFrame: frame, maxValues: 0}), null);
  assert.equal(gets, 0);
});

test('capture preserves rejected material accessors without invoking them', () => {
  const material = new THREE.MeshBasicMaterial(), scene = sceneWith(material);
  let reads = 0;
  const getter = () => { reads++; return .5; };
  Object.defineProperty(material, 'opacity', {get: getter, configurable: true});
  const captured = captureThreeMaterialState(THREE, scene);
  assert.equal(reads, 0);
  assert.equal(Object.getOwnPropertyDescriptor(captured.materials.get(material), 'opacity').get, getter);
  const color = new THREE.Color();
  Object.defineProperty(color, 'r', {get: getter, configurable: true});
  material.color = color;
  const next = captureThreeMaterialState(THREE, scene);
  assert.equal(reads, 0);
  assert.equal(next.materials.get(material).color, color, 'custom accessor-backed values keep their existing live receiver');
});

test('material snapshots bypass inherited setters and keep field flags, aliases and symbol metadata', () => {
  const m = new THREE.MeshBasicMaterial(), symbol = Symbol('metadata');
  const prototype = Object.create(Object.getPrototypeOf(m), {alias: {set() { assert.fail('setter'); }}});
  Object.setPrototypeOf(m, prototype);
  for (const key of ['alias', '__proto__']) Object.defineProperty(m, key,
    {value: m.color, enumerable: true, writable: true, configurable: true});
  Object.defineProperty(m, 'hidden', {value: m.color});
  Object.defineProperty(m, symbol, {value: m.color});
  const state = captureThreeMaterialState(THREE, sceneWith(m)).materials.get(m);
  assert.equal(Object.getPrototypeOf(state), prototype);
  assert.deepEqual(Reflect.ownKeys(state), Reflect.ownKeys(m));
  assert.notEqual(state.color, m.color);
  assert.equal(state.alias, state.color);
  assert.equal(state.__proto__, state.color);
  assert.deepEqual(Object.getOwnPropertyDescriptor(state, 'hidden'),
    {value: state.color, enumerable: false, writable: false, configurable: false});
  assert.equal(state[symbol], m.color);
});

test('material value, identity and graph limits reject before returning a partial packet', () => {
  const scene = sceneWith(new THREE.MeshBasicMaterial(), new THREE.MeshBasicMaterial());
  assert.throws(() => captureThreeMaterialState(THREE, scene, {maxValues: 1}), {code: 'THREE_MATERIAL_SNAPSHOT_LIMIT'});
  assert.throws(() => captureThreeMaterialState(THREE, scene, {maxMaterials: 1}), {code: 'THREE_MATERIAL_SNAPSHOT_LIMIT'});
  assert.throws(() => captureThreeMaterialState(THREE, scene, {maxNodes: 1}), {code: 'THREE_MATERIAL_SNAPSHOT_LIMIT'});
  scene.children.push(scene);
  assert.throws(() => captureThreeMaterialState(THREE, scene), {code: 'THREE_MATERIAL_SNAPSHOT_GRAPH'});
});

test('array-valued userData remains borrowed metadata outside the capture budget', () => {
  const material = new THREE.MeshBasicMaterial(), scene = sceneWith(material);
  const metadata = new Array(100000).fill(0); let nested = metadata;
  for (let i = 0; i < 6000; i++) { const next = []; nested[0] = next; nested = next; }
  material.userData = metadata;
  const captured = captureThreeMaterialState(THREE, scene, {maxValues: 256});
  assert.equal(captured.materials.get(material).userData, metadata);
  assert.ok(captured.values < 256);
});

test('exotic material selectors preserve their live receiver without invoking custom methods', () => {
  const material = new THREE.MeshBasicMaterial(); let calls = 0;
  class Selectors extends Array {
    [Symbol.iterator]() { calls++; return super[Symbol.iterator](); }
  }
  const subclass = new Selectors(material), iterable = [material], mapped = [material];
  iterable[Symbol.iterator] = function () { calls++; return Array.prototype[Symbol.iterator].call(this); };
  mapped.map = function (...args) { calls++; return Array.prototype.map.apply(this, args); };
  for (const selector of [subclass, iterable, mapped]) {
    const scene = sceneWith(selector);
    assert.equal(captureThreeMaterialState(THREE, scene), null);
    assert.equal(scene.children[0].material, selector);
  }
  assert.equal(calls, 0);
});

test('WebGL selections retain material identities and live shader uniform aliases', () => {
  const light = new THREE.DirectionalLight(), camera = new THREE.PerspectiveCamera();
  const a = new THREE.ShaderMaterial({uniforms: {lightPosition: {value: light.position}}});
  const b = new THREE.MeshPhongMaterial(), original = [a, b], scene = sceneWith(original);
  const mesh = scene.children[0], geometry = mesh.geometry;
  const first = captureThreeMaterialState(THREE, scene, {selectionOnly: true, camera});
  original[0] = b; mesh.material = b;
  light.position.set(2, 3, 4); a.opacity = .25;
  assert.deepEqual(first.objects.get(mesh), [a, b]);
  assert.equal(first.materials.get(a), a);
  assert.equal(first.materials.get(b), b);
  assert.equal(first.materials.get(a).uniforms.lightPosition.value, light.position);
  assert.deepEqual(first.materials.get(a).uniforms.lightPosition.value.toArray(), [2, 3, 4]);
  assert.equal(first.materials.get(a).opacity, .25);
  assert.equal(mesh.material, b); assert.equal(mesh.geometry, geometry);
  const next = captureThreeMaterialState(THREE, scene, {selectionOnly: true, camera});
  assert.equal(next.objects.get(mesh), b);
  assert.equal(next.materials.has(a), false);
});

test('WebGL physical material selections retain the pinned live reflectivity alias', () => {
  const material = new THREE.MeshPhysicalMaterial({transmission: .75}), scene = sceneWith(material);
  const camera = new THREE.PerspectiveCamera(), descriptor = Object.getOwnPropertyDescriptor(material, 'reflectivity');
  let calls = 0;
  Object.defineProperty(descriptor.get, 'toString', {get() { calls++; throw new Error('application function inspection'); }});
  const selected = captureThreeMaterialState(THREE, scene, {selectionOnly: true, camera});
  assert.ok(selected);
  assert.equal(selected.materials.get(material), material);
  assert.equal(selected.cameraSafe(), true);
  material.ior = 2;
  assert.equal(selected.materials.get(material).reflectivity, THREE.MathUtils.clamp(2.5 / 3, 0, 1));
  assert.equal(Object.getOwnPropertyDescriptor(material, 'reflectivity').get, descriptor.get);
  assert.equal(calls, 0, 'eligibility uses intrinsic source inspection, never an authored toString');
  Object.defineProperty(material, 'ior', {get() { calls++; return 1.5; }, configurable: true});
  assert.equal(selected.cameraSafe(), false, 'accepted selectors recheck dependent data descriptors');
  assert.equal(calls, 0);
});

test('WebGL physical selector admission survives emitted constructor formatting and renamed bindings', async () => {
  // Compile only the unchanged pinned class, not an application bundle. This
  // deliberately renames its imported clamp binding and reformats both fresh
  // per-instance functions, as actual emitted modules can do.
  const source = Function.prototype.toString.call(THREE.MeshPhysicalMaterial);
  const modules = new Map([
    ['entry', "export {default as Type} from 'physical'; export const clamp = 17;"],
    ['physical', "import {MeshStandardMaterial, Vector2, Color} from 'pinned-base'; import {clamp} from 'pinned-math'; export default " + source],
    ['pinned-math', 'export const clamp = ' + Function.prototype.toString.call(THREE.MathUtils.clamp) + ';'],
  ]);
  const bundle = await rollup({input: 'entry', external: ['pinned-base'], plugins: [{name: 'pinned-physical-fixture',
    resolveId: id => modules.has(id) ? id : null, load: id => modules.get(id) ?? null}]});
  let code;
  try { code = (await bundle.generate({format: 'cjs', compact: true})).output[0].code; }
  finally { await bundle.close(); }
  const exported = {};
  new Function('exports', 'require', code)(exported, name => { assert.equal(name, 'pinned-base'); return THREE; });
  const Type = exported.Type;
  const material = new Type({transmission: .5}), scene = sceneWith(material), camera = new THREE.PerspectiveCamera();
  const three = {...THREE, MeshPhysicalMaterial: Type};
  assert.notEqual(Function.prototype.toString.call(Type), source);
  const selected = captureThreeMaterialState(three, scene, {selectionOnly: true, camera});
  assert.ok(selected);
  assert.equal(selected.materials.get(material), material);
  assert.equal(selected.cameraSafe(), true);
});

test('WebGL physical selector eligibility rejects changed or fabricated accessors without invoking them', () => {
  const source = new THREE.MeshPhysicalMaterial(), original = Object.getOwnPropertyDescriptor(source, 'reflectivity');
  let calls = 0;
  const getter = () => { calls++; throw new Error('application getter'); };
  const setter = () => { calls++; throw new Error('application setter'); };
  getter.toString = () => { calls++; return Function.prototype.toString.call(original.get); };
  setter.toString = () => { calls++; return Function.prototype.toString.call(original.set); };
  const mutations = [
    descriptors => { descriptors.reflectivity.get = getter; },
    descriptors => { descriptors.reflectivity.set = setter; },
    descriptors => { descriptors.reflectivity.get = undefined; },
    descriptors => { descriptors.reflectivity.set = undefined; },
    descriptors => { descriptors.reflectivity.enumerable = true; },
    descriptors => { descriptors.reflectivity.configurable = true; },
    descriptors => { descriptors.ior = {get: getter, configurable: true}; },
    descriptors => { descriptors.ior.value = {valueOf: getter}; },
    descriptors => { descriptors.opacity = {get: getter, configurable: true}; },
    descriptors => { descriptors[Symbol('custom')] = {get: getter}; },
    descriptors => { descriptors.isMeshPhysicalMaterial.value = false; },
    descriptors => { descriptors.onBeforeCompile = {value: getter}; },
  ];
  for (const mutate of mutations) {
    const descriptors = Object.getOwnPropertyDescriptors(source); mutate(descriptors);
    const material = Object.create(THREE.MeshPhysicalMaterial.prototype, descriptors);
    assert.equal(captureThreeMaterialState(THREE, sceneWith(material), {selectionOnly: true}), null);
  }
  const wrongPrototype = Object.create(THREE.MeshStandardMaterial.prototype, Object.getOwnPropertyDescriptors(source));
  assert.equal(captureThreeMaterialState(THREE, sceneWith(wrongPrototype), {selectionOnly: true}), null);
  assert.equal(calls, 0);
});

test('WebGL material selection leaves projection and upload hooks on their source path', () => {
  let calls = 0;
  const hook = () => { calls++; };
  const mutations = [
    ({scene}) => { scene.onBeforeRender = hook; },
    ({mesh}) => { mesh.onAfterRender = hook; },
    ({scene}) => { scene.updateMatrixWorld = hook; },
    ({mesh}) => { mesh.updateMatrix = hook; },
    ({camera}) => { camera.updateMatrixWorld = hook; },
    ({camera}) => { camera.updateMatrix = hook; },
    ({material}) => { material.onBeforeRender = hook; },
    ({material}) => { material.onBeforeCompile = hook; },
    ({material}) => { material.customProgramCacheKey = hook; },
    ({mesh}) => { mesh.intersectsFrustum = hook; },
    ({mesh}) => { mesh.layers.test = hook; },
    ({mesh}) => { mesh.boundingSphere = null; mesh.computeBoundingSphere = hook; },
    ({geometry}) => { geometry.computeBoundingSphere = hook; },
    ({geometry}) => { geometry.attributes.position.onUpload(hook); },
    ({geometry}) => { geometry.setIndex([0, 1, 2]); geometry.index.onUpload(hook); },
    ({geometry}) => {
      const data = new THREE.InterleavedBuffer(new Float32Array(9), 3);
      data.onUpload(hook); geometry.setAttribute('position', new THREE.InterleavedBufferAttribute(data, 3, 0));
    },
    ({geometry}) => { geometry.morphAttributes.position = [new THREE.Float32BufferAttribute(9, 3).onUpload(hook)]; },
    ({scene}) => { const lod = new THREE.LOD(); lod.update = hook; scene.add(lod); },
  ];
  for (const mutate of mutations) {
    const material = new THREE.MeshBasicMaterial(), scene = sceneWith(material), mesh = scene.children[0];
    const camera = new THREE.PerspectiveCamera(), geometry = mesh.geometry;
    geometry.setAttribute('position', new THREE.Float32BufferAttribute(9, 3));
    mutate({scene, mesh, material, camera, geometry});
    assert.equal(captureThreeMaterialState(THREE, scene, {selectionOnly: true, camera}), null);
  }
  assert.equal(calls, 0, 'capture never invokes the hooks it detects');
});

test('WebGL selector eligibility never invokes accessor-backed or exotic source state', () => {
  let calls = 0;
  const getter = () => { calls++; throw new Error('capture must not invoke source accessor'); };
  const mutations = [
    ({mesh}) => { Object.defineProperty(mesh, 'material', {get: getter}); },
    ({mesh}) => { Object.defineProperty(mesh, 'onBeforeRender', {get: getter}); },
    ({scene}) => { Object.defineProperty(scene, 'children', {get: getter}); },
    ({camera}) => { Object.defineProperty(camera, 'updateMatrixWorld', {get: getter}); },
    ({material}) => { Object.defineProperty(material, 'onBeforeCompile', {get: getter}); },
    ({mesh, material}) => { const array = [material]; Object.defineProperty(array, '0', {get: getter}); mesh.material = array; },
    ({mesh, material}) => { const array = [material]; array[Symbol.iterator] = getter; mesh.material = array; },
    ({geometry}) => { Object.defineProperty(geometry.attributes.position, 'onUploadCallback', {get: getter}); },
    ({mesh}) => { Object.defineProperty(mesh.layers, 'mask', {get: getter}); },
    ({geometry}) => { geometry.addGroup(0, 3, 0); Object.defineProperty(geometry.groups[0], 'materialIndex', {get: getter}); },
    ({geometry}) => { geometry.groups.push(Object.assign(Object.create({get materialIndex() { return getter(); }}), {start: 0, count: 3})); },
  ];
  for (const mutate of mutations) {
    const material = new THREE.MeshBasicMaterial(), scene = sceneWith(material), mesh = scene.children[0];
    const camera = new THREE.PerspectiveCamera(), geometry = mesh.geometry;
    geometry.setAttribute('position', new THREE.Float32BufferAttribute(9, 3));
    mutate({scene, mesh, material, camera, geometry});
    assert.equal(captureThreeMaterialState(THREE, scene, {selectionOnly: true, camera}), null);
  }
  assert.equal(calls, 0);
});

test('WebGL selector checks hidden string accessors and still requests later symbol descriptors', () => {
  const scene = sceneWith(new THREE.MeshBasicMaterial()), symbol = Symbol('custom'), seen = [];
  const get = () => assert.fail('selector invoked an accessor');
  Object.defineProperty(scene, symbol, {get});
  const proxy = new Proxy(scene, {
    ownKeys: target => ['missing', ...Reflect.ownKeys(target)],
    getOwnPropertyDescriptor(target, key) {
      seen.push(key);
      return Reflect.getOwnPropertyDescriptor(target, key);
    },
  });
  assert.ok(captureThreeMaterialState(THREE, proxy, {selectionOnly: true}));
  seen.length = 0;
  Object.defineProperty(scene, 'hidden', {get});
  assert.equal(captureThreeMaterialState(THREE, proxy, {selectionOnly: true}), null);
  assert.deepEqual(seen, ['missing', ...Reflect.ownKeys(scene)]);
});

test('WebGL selector capture enforces pending-value, identity and graph budgets', () => {
  const scene = sceneWith(new THREE.MeshBasicMaterial(), new THREE.MeshPhongMaterial());
  for (const limits of [{maxValues: 2}, {maxMaterials: 1}, {maxNodes: 1}])
    assert.throws(() => captureThreeMaterialState(THREE, scene, {selectionOnly: true, ...limits}),
      {code: 'THREE_MATERIAL_SNAPSHOT_LIMIT'});
  scene.children.push(scene);
  assert.throws(() => captureThreeMaterialState(THREE, scene, {selectionOnly: true}),
    {code: 'THREE_MATERIAL_SNAPSHOT_GRAPH'});
});

test('WebGL selector capture with copyMaterialValues snapshots Red-A/Blue-B, preserves accessors and leaves ShaderMaterial identity', () => {
  const basic = new THREE.MeshBasicMaterial({color: 0xff0000, opacity: 0.25});
  const physical = new THREE.MeshPhysicalMaterial({ior: 1.5, color: 0x112233});
  const shader = new THREE.ShaderMaterial({uniforms: {uTint: {value: new THREE.Color(0xff0000)}}});
  const scene = sceneWith(basic, physical, shader);

  const snapA = captureThreeMaterialState(THREE, scene, {selectionOnly: true, copyMaterialValues: true});
  basic.color.setHex(0x0000ff);
  basic.opacity = 1.0;
  physical.ior = 2.0;
  physical.color.setHex(0x445566);
  const snapB = captureThreeMaterialState(THREE, scene, {selectionOnly: true, copyMaterialValues: true});

  assert.notEqual(snapA.materials.get(basic), basic);
  assert.equal(snapA.materials.get(basic).color.getHex(), 0xff0000);
  assert.equal(snapA.materials.get(basic).opacity, 0.25);
  assert.equal(snapB.materials.get(basic).color.getHex(), 0x0000ff);
  assert.equal(snapB.materials.get(basic).opacity, 1.0);
  assert.equal(Object.getPrototypeOf(snapA.materials.get(basic)), Object.getPrototypeOf(basic));

  // MeshPhysicalMaterial.reflectivity is a prototype getter derived from `this.ior`.
  const physA = snapA.materials.get(physical);
  const physB = snapB.materials.get(physical);
  assert.equal(physA.ior, 1.5);
  assert.equal(physB.ior, 2.0);
  assert.notEqual(physA.reflectivity, physB.reflectivity);
  assert.ok(Math.abs(physA.reflectivity - 0.5) < 1e-6);

  // ShaderMaterial keeps original key identity in selectionOnly mode (uniforms captured separately).
  assert.equal(snapA.materials.get(shader), shader);
  assert.equal(snapA.materials.get(shader).isShaderMaterial, true);
  assert.ok(snapA.values > 10, `expected copied descriptors counted in snapA.values, got ${snapA.values}`);
  // Override material values are also copied independently.
  const override = new THREE.MeshBasicMaterial({color: 0x00ff00});
  const snapOv = captureThreeMaterialState(THREE, scene, {selectionOnly: true, copyMaterialValues: true, overrideMaterial: override});
  override.color.setHex(0xff00ff);
  assert.equal(snapOv.materials.get(override).color.getHex(), 0x00ff00);
  // Budget still fails closed when maxValues cannot cover copied descriptors.
  assert.throws(() => captureThreeMaterialState(THREE, scene, {selectionOnly: true, copyMaterialValues: true, maxValues: 10}),
    {code: 'THREE_MATERIAL_SNAPSHOT_LIMIT'});
});
