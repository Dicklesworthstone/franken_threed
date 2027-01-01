/** Production graph preparation and storage residency, with structural r186
 * descriptors, a recording builder/device and a controlled submission driver.
 * The three unrelated graph-context imports are isolated below. This suite
 * does not compile WGSL, execute a compute shader or instantiate the renderer.
 */
import test from 'node:test';
import assert from 'node:assert/strict';
import {register} from 'node:module';
import * as T from '../../upstream/three.js/build/three.webgpu.js';
import {createThreeStorageTextures} from './three_storage_textures.mjs';

// Keep the actual program module intact. Fail if this texture-only fixture
// unexpectedly enters generated-attribute, shadow or render-pipeline behavior.
const unsupported = `const unexpected = () => { throw new Error('Unexpected graph context in storage-input fixture'); };`;
const contexts = {
  './three_node_attributes.mjs': `${unsupported}
    export const createThreeNodeAttributes = () => ({dispose() {}, register: unexpected, capture: unexpected, validate: unexpected});
    export const inspectThreeNodeStorageAttribute = unexpected, inspectThreeNodeSharedAttribute = unexpected;`,
  './three_node_shadows.mjs': `${unsupported}
    export const registerThreeNativeShadow = unexpected, updateThreeNativeShadow = unexpected;
    export const inspectThreeNativeShadowFilter = unexpected, inspectThreeNativeShadowGraph = unexpected;
    export const withThreeNativeComputePrerequisites = unexpected, assertThreeNativeTextureWrite = unexpected;
    export const captureThreeNativeShadowGraphs = () => nodes => {
      if (nodes.length) unexpected();
      return {roots: new Map(), children: new Map(), replacements: new Map()};
    };
    export const installThreeNativeShadowTargets = renderer => {
      if (typeof renderer._targets?.capture === 'function') unexpected();
    };`,
  './three_node_passes.mjs': `${unsupported}
    export const inspectThreePipelineContext = () => null, inspectThreeMRT = () => null;
    export const inspectThreeNativePass = unexpected, updateThreeNativePass = unexpected, inspectThreeNativeCamera = unexpected;
    export const inspectThreeLightingContext = (three, context) => {
      if (context != null) unexpected();
      return null;
    };`,
};
register('data:text/javascript,' + encodeURIComponent(`
  const contexts = ${JSON.stringify(contexts)};
  export async function resolve(specifier, context, next) {
    if (context.parentURL && new URL(context.parentURL).pathname.endsWith('/three_node_program.mjs') &&
        Object.hasOwn(contexts, specifier))
      return {url: 'data:text/javascript,' + encodeURIComponent(contexts[specifier]), shortCircuit: true};
    return next(specifier, context);
  }
`), import.meta.url);
const {createThreeNodePrograms} = await import('./three_node_program.mjs');

let id = 0;
class Events {
  constructor() { this.listeners = new Map(); }
  addEventListener(type, fn) { const set = this.listeners.get(type) ?? new Set(); set.add(fn); this.listeners.set(type, set); }
  removeEventListener(type, fn) { this.listeners.get(type)?.delete(fn); }
  dispose() { for (const fn of [...this.listeners.get('dispose') ?? []]) fn({type: 'dispose', target: this}); }
}
class Texture extends Events {
  constructor() {
    super(); this.id = ++id; this.uuid = `texture-${id}`; this.isTexture = true;
    Object.assign(this, {image: {width: 4, height: 4}, source: {version: 0}, version: 0,
      type: 'u8', format: 'rgba', colorSpace: '', channel: 0, minFilter: 'nearest', magFilter: 'nearest',
      wrapS: 'clamp', wrapT: 'clamp', anisotropy: 1, compareFunction: null,
      generateMipmaps: false, mipmapsAutoUpdate: true, mipmaps: [], internalFormat: null});
  }
}
class StorageTexture extends Texture { constructor() { super(); this.isStorageTexture = true; } }
class StorageArrayTexture extends StorageTexture {
  constructor() { super(); this.isArrayTexture = true; this.image.depth = 3; this.mipmapsAutoUpdate = undefined; }
}
class Storage3DTexture extends StorageTexture {
  constructor() { super(); this.is3DTexture = true; this.image.depth = 3; this.wrapR = 'clamp'; this.mipmapsAutoUpdate = undefined; }
}
class DataArrayTexture extends Texture { constructor() { super(); this.isDataArrayTexture = this.isArrayTexture = true; this.image.depth = 3; } }
class Node {
  constructor(children = []) { this.isNode = true; this.children = children; }
  getChildren() { return this.children; }
}
class TextureNode extends Node {
  constructor(value, {stage = 2, sampler = true, layer = null} = {}) {
    super(); Object.assign(this, {value, isTextureNode: true, sampler, stage, depthNode: layer,
      levelNode: null, biasNode: null, gradNode: null, gatherNode: null, updateMatrix: true,
      groupNode: {name: 'object'}});
  }
  getBase() { return this; }
  isSampleCompare() { return false; }
}
class Texture3DNode extends TextureNode {
  constructor(value, options) { super(value, options); this.isTexture3DNode = true; this.updateMatrix = false; }
}
class Material extends Events {
  constructor() { super(); this.isMaterial = true; this.version = 0; this.lights = false; this.fog = false; this.alphaToCoverage = false; }
  get alphaTest() { return this._alphaTest ?? 0; }
  set alphaTest(value) { this._alphaTest = value; }
  onBeforeCompile() {}
  onBeforeRender() {}
  customProgramCacheKey() { return 'fixture'; }
}
class NodeMaterial extends Material {
  constructor() { super(); this.isNodeMaterial = true; }
  customProgramCacheKey() { return 'fixture-node'; }
}
class MeshBasicNodeMaterial extends NodeMaterial { constructor() { super(); this.isMeshBasicNodeMaterial = true; } }
class BufferGeometry extends Events { constructor() { super(); this.id = ++id; this.attributes = {}; this.morphAttributes = {}; } }
class Mesh extends Events { constructor(geometry, material) { super(); this.geometry = geometry; this.material = material; } }
class WGSLNodeBuilder {
  constructor(object, renderer) { Object.assign(this, {object, renderer, context: {}}); }
  build() {
    this.renderer.builds++;
    this.nodes = new Set([this.material.colorNode, this.material.positionNode].filter(Boolean));
    for (const node of this.nodes) for (const child of node.getChildren()) this.nodes.add(child);
    if (this.material.map) this.nodes.add(new TextureNode(this.material.map));
    this.updateBeforeNodes = [...this.nodes].filter(node => node.before);
    this.updateNodes = [...this.nodes].filter(node => node.update);
    this.updateAfterNodes = [...this.nodes].filter(node => node.after);
    const bindings = [], seen = new Set();
    for (const node of this.nodes) if (node.isTextureNode && !seen.has(node.value.uuid)) {
      seen.add(node.value.uuid);
      if (node.sampler) bindings.push({textureNode: node, isSampler: true, visibility: node.stage});
      bindings.push({textureNode: node, isSampler: true, isSampledTexture: true, visibility: node.stage,
        store: node.forceStore === true});
    }
    this.bindings = [{name: 'object', bindings}]; this.structs = {fragment: []};
    this.vertexShader = '// recording vertex builder'; this.fragmentShader = '// recording fragment builder';
  }
  getBindings() { return this.bindings; }
  getAttributesArray() { return []; }
}
const THREE = {REVISION: '186', Texture, StorageTexture, StorageArrayTexture, Storage3DTexture, DataArrayTexture, Texture3DNode,
  Node, TextureNode, Material, NodeMaterial, MeshBasicNodeMaterial, BufferGeometry, Mesh, QuadMesh: T.QuadMesh, WGSLNodeBuilder,
  RenderObjectRefreshType: {NONE: 0, SHARED: 1, FULL: 2},
  UnsignedByteType: 'u8', HalfFloatType: 'f16', FloatType: 'f32', IntType: 'i32', UnsignedIntType: 'u32',
  RGBAFormat: 'rgba', RedFormat: 'r', RGFormat: 'rg', RedIntegerFormat: 'ri', RGIntegerFormat: 'rgi', RGBAIntegerFormat: 'rgbai', RGBIntegerFormat: 'rgbi',
  NoColorSpace: '', LinearSRGBColorSpace: 'linear', SRGBColorSpace: 'srgb',
  NearestFilter: 'nearest', LinearFilter: 'linear', NearestMipmapNearestFilter: 'nn', NearestMipmapLinearFilter: 'nl',
  LinearMipmapNearestFilter: 'ln', LinearMipmapLinearFilter: 'll', ClampToEdgeWrapping: 'clamp', RepeatWrapping: 'repeat', MirroredRepeatWrapping: 'mirror',
  CubeReflectionMapping: 'cube', CubeRefractionMapping: 'cube-refraction', CubeUVReflectionMapping: 'cubeuv',
  EquirectangularReflectionMapping: 'equirect', EquirectangularRefractionMapping: 'equirect-refraction', DoubleSide: 2,
};
for (const name of ['MeshNormalNodeMaterial', 'MeshMatcapNodeMaterial', 'MeshToonNodeMaterial', 'MeshLambertNodeMaterial', 'MeshPhongNodeMaterial', 'MeshStandardNodeMaterial', 'MeshPhysicalNodeMaterial', 'ShadowNodeMaterial', 'SpriteNodeMaterial'])
  THREE[name] = class extends NodeMaterial {};
for (const name of ['MeshBasicMaterial', 'MeshToonMaterial', 'MeshLambertMaterial', 'MeshPhongMaterial', 'MeshStandardMaterial', 'MeshPhysicalMaterial', 'ShadowMaterial'])
  THREE[name] = class extends Material {};
for (const name of ['anisotropy', 'clearcoat', 'iridescence', 'dispersion', 'retroreflectivity', 'sheen', 'transmission'])
  Object.defineProperty(THREE.MeshPhysicalMaterial.prototype, name, {
    get() { return this[`_${name}`] ?? 0; }, set(value) { this[`_${name}`] = value; },
  });
for (const name of ['AmbientLight', 'AmbientLightNode', 'DirectionalLight', 'DirectionalLightNode', 'HemisphereLight', 'HemisphereLightNode',
  'PointLight', 'PointLightNode', 'SpotLight', 'SpotLightNode', 'StandardNodeLibrary', 'BufferNode', 'UniformArrayNode', 'BufferAttributeNode',
  'PMREMNode', 'MaterialReferenceNode', 'ShadowNode', 'OutputStructNode', 'MRTNode', 'Fog', 'FogExp2', 'Color', 'Camera',
  'AnalyticLightNode', 'LightingContextNode', 'ComputeNode', 'VarNode'])
  THREE[name] = class {};
THREE.TSL = {lights: nodes => {
  assert.deepEqual(nodes, [], 'the storage fixture has no analytic lights');
  return new Node();
}};
THREE.DepthTexture = class extends Texture {}; THREE.CubeTexture = class extends Texture {};
THREE.CubeDepthTexture = class extends THREE.DepthTexture {}; THREE.RenderTarget = class {};

function gpu(features = []) {
  const textures = [], events = [], samplers = [], scopes = [];
  let lose; const lost = new Promise(resolve => { lose = resolve; });
  const device = {features: new Set(features), textures, events, samplers, lost, lose,
    limits: {maxTextureDimension3D: 32, maxTextureDimension2D: 64, maxTextureArrayLayers: 8, maxComputeWorkgroupsPerDimension: 65535},
    pushErrorScope(type) { scopes.push(type); }, popErrorScope() { assert.ok(scopes.pop()); return Promise.resolve(null); },
    createTexture(descriptor) {
      const bytes = descriptor.format === 'rgba32float' ? 16 : ['rgba16float', 'rg32float'].includes(descriptor.format) ? 8 : 4;
      const native = {descriptor, pixels: new Uint8Array(descriptor.size.reduce((a, b) => a * b, 1) * bytes), destroyed: false,
        createView(options = {}) { return {texture: native, options}; }, destroy() { this.destroyed = true; }};
      textures.push(native); return native;
    },
    createSampler(descriptor) { const value = {...descriptor}; samplers.push(value); return value; },
    createShaderModule(descriptor) { return descriptor; }, createBindGroupLayout(descriptor) { return descriptor; },
    createPipelineLayout(descriptor) { return descriptor; }, createBindGroup(descriptor) { return descriptor; },
    createRenderPipeline(descriptor) { return {descriptor, getBindGroupLayout: () => ({})}; },
    createComputePipeline(descriptor) { return {descriptor, getBindGroupLayout: () => ({})}; },
    createCommandEncoder(descriptor) {
      const commands = [];
      const pass = kind => ({setPipeline() {}, setBindGroup() {}, draw() {}, dispatchWorkgroups() {}, end() { commands.push(kind); }});
      return {beginRenderPass: () => pass('render-mip'), beginComputePass: () => pass('array-mip'),
        finish: () => ({descriptor, commands})};
    },
  };
  device.queue = {submit(commands) { events.push(...commands); }, onSubmittedWorkDone() { events.push('fence'); return Promise.resolve(); }};
  return device;
}
function rig(t, {features = [], maxBytes, maxTextures} = {}) {
  const device = gpu(features), lifetime = new AbortController();
  const storage = createThreeStorageTextures(THREE, {getDevice: () => device, signal: lifetime.signal, maxBytes, maxTextures});
  // This fixture drives the same storage-owner methods as the renderer's
  // unified sampled-input adapter. No CPU upload pool exists in this fixture.
  const shared = {layoutOf: binding => storage.layout(storage.captureBinding(binding))};
  const frame = {updateNode: node => node.update?.(), updateBeforeNode: node => node.before?.(), updateAfterNode: node => node.after?.()};
  const renderer = {_device: device, _nodes: {nodeFrame: frame}, info: {calls: 1}, builds: 0,
    hasFeature: name => device.features.has(name), getRenderTarget: () => null,
    _getSampledTextureInputs: () => shared,
    backend: {utils: {getTextureSampleData: () => ({samples: 1, primarySamples: 1, isMSAA: false})}}};
  const owner = createThreeNodePrograms({three: THREE, renderer});
  const material = new MeshBasicNodeMaterial(), object = new Mesh(new BufferGeometry(), material);
  const texture = new StorageTexture(), node = new TextureNode(texture); material.colorNode = node;
  t.after(() => { owner.dispose(); storage.dispose(); });
  const compile = () => owner.compile(material, object);
  const capture = descriptor => owner.captureDraw(descriptor).textures.map(binding => storage.captureBinding(binding));
  return {device, storage, shared, renderer, owner, material, object, texture, node, compile, capture, lifetime};
}
const formats = [
  ['rgba8unorm', 'u8', 'rgba'], ['rgba16float', 'f16', 'rgba'], ['r32float', 'f32', 'r'],
  ['rg32float', 'f32', 'rg'], ['rgba32float', 'f32', 'rgba'],
];
for (const array of [false, true]) for (const [format, type, channels] of formats) {
  test(`${array ? 'array' : '2D'} ${format}: graph layouts agree with the authoritative storage owner`, t => {
    const f = rig(t), texture = array ? new StorageArrayTexture() : f.texture;
    texture.type = type; texture.format = channels; f.node.value = texture;
    if (array) f.node.depthNode = new Node();
    const d = f.compile(), snapshots = f.capture(d), entries = d.groups[0].entries;
    assert.equal(f.device.textures.length, 0, 'compilation and capture do not allocate a GPU image');
    snapshots.forEach((snapshot, i) => assert.deepEqual(f.storage.layout(snapshot),
      entries[i].texture ? {texture: entries[i].texture} : {sampler: entries[i].sampler}));
    assert.equal(entries[1].texture.viewDimension, array ? '2d-array' : '2d');
    assert.equal(entries[1].texture.sampleType, type === 'f32' ? 'unfilterable-float' : 'float');
    const write = f.storage.captureBinding({texture, isSampledTexture: true, store: true, access: 'writeOnly'});
    const producer = f.storage.resolve(write).texture; producer.pixels.fill(73); f.storage.written([write]);
    f.storage.validateDispatch(snapshots);
    const consumer = f.storage.resolve(snapshots[1]);
    assert.equal(consumer.texture, producer); assert.ok(consumer.texture.pixels.every(value => value === 73));
    assert.equal(f.device.textures.length, 1); assert.equal(f.device.events.length, 0, 'reading adds no transfer or fence');
    assert.equal(f.compile(), d, 'GPU content updates do not recompile the graph');
  });
}
for (const stage of [1, 2, 3]) test(`storage sampling retains stage visibility ${stage}`, t => {
  const f = rig(t); f.node.stage = stage; const d = f.compile();
  for (const binding of d.groups[0].entries) assert.equal(binding.visibility, stage);
});
test('unfiltered texture loads need no sampler binding', t => {
  const f = rig(t); f.node.sampler = false; f.texture.type = 'f32'; f.texture.format = 'r';
  const d = f.compile(), snapshots = f.capture(d);
  assert.equal(snapshots.length, 1); assert.equal(snapshots[0].kind, 'sampled');
  f.storage.resolve(snapshots[0]); assert.equal(f.device.samplers.length, 0);
});
test('linear float32 sampling is admitted only with the real device feature', t => {
  const f = rig(t, {features: ['float32-filterable']});
  f.texture.type = 'f32'; f.texture.minFilter = f.texture.magFilter = 'linear';
  const d = f.compile(), snapshots = f.capture(d);
  assert.equal(d.groups[0].entries[0].sampler.type, 'filtering');
  assert.equal(f.storage.layout(snapshots[0]).sampler.type, 'filtering');
  assert.equal(d.groups[0].entries[1].texture.sampleType, 'float');
  assert.equal(f.storage.resolve(snapshots[0]).minFilter, 'linear');
});
function checkFloatLoads(f, source) {
  // The pinned builder omits a sampler for ordinary FloatType reads on
  // this device. A forced linear sampler is still illegal.
  source.type = T.FloatType;
  source.minFilter = source.magFilter = T.LinearFilter;
  const builder = new T.WGSLNodeBuilder(new T.Mesh(), f.renderer);
  assert.ok(builder.isUnfilterable(source));
  assert.throws(() => f.storage.captureBinding({texture: f.texture, isSampler: true}), {code: 'THREE_STORAGE_TEXTURE_SAMPLER'});
  f.node.sampler = false;
  const program = f.compile();
  assert.equal(program.groups[0].entries[0].texture.sampleType, 'unfilterable-float');
  assert.deepEqual(f.capture(program).map(s => s.kind), ['sampled']);
  assert.equal(f.device.samplers.length, 0);
}
test('unfilterable float32 permits loads but rejects bias before builder or GPU work', t => {
  const f = rig(t); f.texture.type = 'f32'; f.texture.minFilter = f.texture.magFilter = 'linear';
  f.node.biasNode = new Node();
  assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_TEXTURE'});
  assert.equal(f.renderer.builds, 0); assert.equal(f.device.textures.length, 0);
  f.node.biasNode = null;
  checkFloatLoads(f, new T.StorageTexture());
});
test('compatible texture replacement reuses the graph but queued bindings retain the earlier image', t => {
  const f = rig(t), d = f.compile(), first = f.capture(d), secondTexture = new StorageTexture();
  f.node.value = secondTexture; assert.equal(f.compile(), d); const second = f.capture(d);
  const a = f.storage.resolve(first[1]), b = f.storage.resolve(second[1]);
  assert.notEqual(a.texture, b.texture); assert.equal(first[1].entry.texture, f.texture);
  assert.equal(second[1].entry.texture, secondTexture);
  a.texture.pixels.fill(11); b.texture.pixels.fill(29);
  assert.equal(f.storage.resolve(first[1]).texture.pixels[0], 11);
  assert.equal(f.storage.resolve(second[1]).texture.pixels[0], 29);
});
test('the ordered consumer sees preceding GPU writes, not capture-time pixels', t => {
  const f = rig(t), d = f.compile(), snapshots = f.capture(d), samples = [];
  const write = f.storage.captureBinding({texture: f.texture, isSampledTexture: true, store: true, access: 'writeOnly'});
  const queue = [
    () => { f.storage.resolve(write).texture.pixels.fill(7); f.storage.written([write]); },
    () => { f.storage.validateDispatch(snapshots); samples.push(f.storage.resolve(snapshots[1]).texture.pixels.slice()); },
    () => { f.storage.resolve(write).texture.pixels.fill(83); f.storage.written([write]); },
    () => { f.storage.validateDispatch(snapshots); samples.push(f.storage.resolve(snapshots[1]).texture.pixels.slice()); },
  ];
  queue.forEach(run => run());
  assert.ok(samples[0].every(value => value === 7)); assert.ok(samples[1].every(value => value === 83));
  assert.equal(f.device.textures.length, 1); assert.equal(f.device.events.length, 0);
});
test('source sampler state is captured independently for queued draws', t => {
  const f = rig(t), d = f.compile(), first = f.capture(d);
  f.texture.wrapS = 'repeat'; f.texture.wrapT = 'mirror';
  assert.equal(f.compile(), d); const second = f.capture(d);
  assert.equal(f.storage.resolve(first[0]).addressModeU, 'clamp-to-edge');
  assert.equal(f.storage.resolve(second[0]).addressModeU, 'repeat');
  assert.equal(f.storage.resolve(second[0]).addressModeV, 'mirror-repeat');
});
test('2D/array replacement rebuilds the graph and rejects the stale descriptor', t => {
  const f = rig(t), d = f.compile(); f.node.value = new StorageArrayTexture();
  assert.throws(() => f.owner.captureDraw(d), {code: 'THREE_NODE_PROGRAM_CHANGED'});
  const next = f.compile(); assert.notEqual(next, d); assert.equal(next.groups[0].entries[1].texture.viewDimension, '2d-array');
});
test('texture alias partition changes rebuild bindings, while live content does not', t => {
  const f = rig(t), sibling = new TextureNode(f.texture);
  f.material.colorNode = new Node([f.node, sibling]); const d = f.compile();
  assert.equal(d.groups[0].entries.length, 2);
  sibling.value = new StorageTexture();
  assert.throws(() => f.owner.captureDraw(d), {code: 'THREE_NODE_PROGRAM_CHANGED'});
  const next = f.compile(); assert.notEqual(next, d); assert.equal(next.groups[0].entries.length, 4);
});
test('2D storage images work in an admitted material map slot', t => {
  const f = rig(t); f.material.map = f.texture; const d = f.compile();
  assert.equal(d.groups[0].entries.length, 2, 'source identity aliases the authored sample and map');
  assert.ok(f.owner.captureDraw(d).textures.every(binding => binding.texture === f.texture));
});
for (const change of [texture => { texture.image.width = 8; }, texture => texture.dispose(),
  texture => { texture.type = 'f16'; }, texture => { texture.generateMipmaps = true; }]) {
  test(`accepted storage bindings reject generation changes: ${change.toString()}`, t => {
    const f = rig(t), snapshots = f.capture(f.compile()); change(f.texture);
    assert.throws(() => f.storage.validateDispatch(snapshots), {code: 'THREE_STORAGE_TEXTURE_STALE'});
    assert.equal(f.device.textures.length, 0);
  });
}
for (const [name, change, code] of [
  ['integer formats', t => { t.type = 'u32'; }, 'THREE_NODE_PROGRAM_TEXTURE'],
  ['volume attached to a 2D node', t => { t.is3DTexture = true; t.image.depth = 4; }, 'THREE_NODE_PROGRAM_TEXTURE'],
  ['CPU pixel shadow', t => { t.image.data = new Uint8Array(64); }, 'THREE_STORAGE_TEXTURE_FORMAT'],
  ['sRGB storage', t => { t.colorSpace = 'srgb'; }, 'THREE_STORAGE_TEXTURE_FORMAT'],
  ['invalid extent', t => { t.image.width = 0; }, 'THREE_STORAGE_TEXTURE_SHAPE'],
  ['depth storage', t => { t.isDepthTexture = true; }, 'THREE_NODE_PROGRAM_TEXTURE'],
]) test(`${name} remains rejected before callbacks or GPU allocation`, t => {
  const f = rig(t); let calls = 0; f.node.before = () => calls++; change(f.texture);
  assert.throws(f.compile, {code}); assert.equal(calls, 0); assert.equal(f.device.textures.length, 0);
});
test('graphics storage-store nodes stay rejected', t => {
  const f = rig(t); f.node.isStorageTextureNode = true;
  assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_TEXTURE'});
});
test('writable bindings introduced by a builder stay rejected', t => {
  const f = rig(t); f.node.forceStore = true;
  assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_BINDING'});
});
test('storage arrays do not implicitly become 2D material maps', t => {
  const f = rig(t); f.material.map = new StorageArrayTexture();
  assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_TEXTURE'});
});
test('a 2D storage sample cannot silently gain an array-layer coordinate', t => {
  const f = rig(t); f.node.depthNode = new Node();
  assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_TEXTURE'});
});
for (const layout of [null, {}, {texture: {sampleType: 'float', viewDimension: 'cube', multisampled: false}},
  {texture: {sampleType: 'float', viewDimension: '2d', multisampled: true}}]) {
  test(`storage admission refuses missing or contradictory owner layout ${JSON.stringify(layout)}`, t => {
    const f = rig(t); f.shared.layoutOf = () => layout;
    assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_TEXTURE'}); assert.equal(f.renderer.builds, 0);
  });
}
test('storage admission cannot fall back to an inferred CPU texture path', t => {
  const f = rig(t); delete f.renderer._getSampledTextureInputs;
  assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_TEXTURE'});
});
test('shared allocation and device limits still apply to graphics consumers', t => {
  const f = rig(t, {maxBytes: 63}), snapshots = f.capture(f.compile());
  assert.throws(() => f.storage.resolve(snapshots[1]), {code: 'THREE_STORAGE_TEXTURE_BUDGET'});
  assert.equal(f.device.textures.length, 0);
});
test('graphics consumers cannot bypass device array layer limits', t => {
  const f = rig(t); f.node.value = new StorageArrayTexture(); f.node.value.image.depth = 9;
  const snapshots = f.capture(f.compile());
  assert.throws(() => f.storage.resolve(snapshots[1]), {code: 'THREE_STORAGE_TEXTURE_LIMIT'});
  assert.equal(f.device.textures.length, 0);
});
for (const array of [false, true]) test(`${array ? 'array' : '2D'} automatic mips remain shared with compute`, t => {
  const f = rig(t), texture = array ? new StorageArrayTexture() : f.texture;
  f.node.value = texture; texture.generateMipmaps = true; texture.mipmapsAutoUpdate = true;
  const d = f.compile(), snapshots = f.capture(d);
  const write = f.storage.captureBinding({texture, isSampledTexture: true, store: true, access: 'writeOnly'});
  const producer = f.storage.resolve(write).texture; f.storage.written([write]);
  const before = f.device.events.length; assert.equal(before, 1);
  const view = f.storage.resolve(snapshots[1]); assert.equal(view.texture, producer);
  assert.equal(f.device.events.length, before, 'the draw does not regenerate an already-current mip chain');
  assert.equal(f.device.textures.length, 1);
});
for (const [type, features, linear] of [[THREE.UnsignedByteType, [], true], [THREE.HalfFloatType, [], true],
  [THREE.FloatType, [], false], [THREE.FloatType, ['float32-filterable'], true]])
  test(`storage array mip updates use ${linear ? 'linear samples' : 'texture loads'} for ${type}`, t => {
    const {storage, device} = rig(t, {features});
    const texture = Object.assign(new StorageArrayTexture(), {type, generateMipmaps: true, mipmapsAutoUpdate: true});
    const pipeline = t.mock.method(device, 'createComputePipeline'), groups = t.mock.method(device, 'createBindGroup');
    const write = storage.captureBinding({texture, isSampledTexture: true, store: true, access: 'writeOnly'});
    const sample = storage.captureBinding({texture, isSampledTexture: true});
    for (let i = 0; i < 2; i++) {
      storage.resolveForCompute(write);
      assert.equal(device.events.length, i);
      storage.resolve(sample); storage.resolve(sample);
      assert.deepEqual(device.events[i].commands, ['array-mip', 'array-mip']);
    }
    assert.equal(pipeline.mock.callCount(), 1);
    const {compute} = pipeline.mock.calls[0].arguments[0];
    assert.match(compute.module.code, linear ? /textureSampleLevel\(/ : /textureLoad\(/);
    assert.deepEqual(device.samplers, linear ? [{minFilter: 'linear', magFilter: 'linear'}] : []);
    for (const [i, call] of groups.mock.calls.entries()) {
      const {entries} = call.arguments[0];
      assert.deepEqual(entries.slice(0, 2).map(e => e.resource.options.baseMipLevel), [i % 2, i % 2 + 1]);
      assert.equal(entries[2]?.resource, device.samplers[0]);
    }
  });
test('a dispatch cannot combine the graphics sampled view with a writer to that same image', t => {
  const f = rig(t), snapshots = f.capture(f.compile());
  const write = f.storage.captureBinding({texture: f.texture, isSampledTexture: true, store: true, access: 'writeOnly'});
  assert.throws(() => f.storage.validateDispatch([...snapshots, write]), {code: 'THREE_STORAGE_TEXTURE_FEEDBACK'});
});
test('device loss invalidates accepted graphics storage inputs', async t => {
  const f = rig(t), snapshots = f.capture(f.compile()); f.device.lose({message: 'lost-test'}); await Promise.resolve();
  assert.throws(() => f.storage.resolve(snapshots[1]), {code: 'THREE_STORAGE_TEXTURE_DEVICE_LOST'});
});
test('renderer lifetime cancellation invalidates accepted graphics storage inputs', t => {
  const f = rig(t), snapshots = f.capture(f.compile()), error = new Error('renderer stopped'); f.lifetime.abort(error);
  assert.throws(() => f.storage.resolve(snapshots[1]), error);
});
test('source update callbacks run once per capture, not during admission or cached compilation', t => {
  const f = rig(t); let before = 0, current = 0, after = 0;
  f.node.before = () => before++; f.node.update = () => current++; f.node.after = () => after++;
  const d = f.compile(); assert.equal(f.compile(), d); assert.deepEqual([before, current, after], [0, 0, 0]);
  f.capture(d); f.owner.after(d); assert.deepEqual([before, current, after], [1, 1, 1]);
  f.capture(d); f.owner.after(d); assert.deepEqual([before, current, after], [2, 2, 2]);
});

test('ordinary 2D/data-array inputs retain their previous graph layout', t => {
  const f = rig(t);
  f.shared.layoutOf = ({texture}) => ({texture: {sampleType: 'float',
    viewDimension: texture.isDataArrayTexture ? '2d-array' : '2d', multisampled: false}});
  for (const texture of [new Texture(), new DataArrayTexture()]) {
    f.node.value = texture; f.node.depthNode = texture.isDataArrayTexture ? new Node() : null;
    const d = f.compile();
    assert.equal(d.groups[0].entries[1].texture.viewDimension, texture.isDataArrayTexture ? '2d-array' : '2d');
    assert.ok(f.owner.captureDraw(d).textures.every(binding => binding.texture === texture));
  }
  assert.equal(f.storage.size, 0, 'ordinary textures never enter storage residency');
});
test('switching between CPU and storage ownership rebuilds an otherwise identical graph', t => {
  const f = rig(t), storageLayout = f.shared.layoutOf;
  f.shared.layoutOf = binding => binding.texture.isStorageTexture ? storageLayout(binding)
    : {texture: {sampleType: 'float', viewDimension: '2d', multisampled: false}};
  const storage = f.compile(); f.node.value = new Texture();
  assert.throws(() => f.owner.captureDraw(storage), {code: 'THREE_NODE_PROGRAM_CHANGED'});
  const cpu = f.compile(); assert.notEqual(cpu, storage);
  f.node.value = f.texture;
  assert.throws(() => f.owner.captureDraw(cpu), {code: 'THREE_NODE_PROGRAM_CHANGED'});
  assert.notEqual(f.compile(), cpu);
});
test('manual storage mip writes do not trigger an automatic graphics-side regeneration', t => {
  const f = rig(t); f.texture.generateMipmaps = true; f.texture.mipmapsAutoUpdate = false;
  const snapshots = f.capture(f.compile());
  const write = f.storage.captureBinding({texture: f.texture, isSampledTexture: true,
    store: true, access: 'writeOnly', mipLevel: 1});
  const native = f.storage.resolve(write).texture; f.storage.written([write]);
  assert.equal(f.storage.resolve(snapshots[1]).texture, native);
  assert.equal(f.device.events.length, 0, 'the owner preserves manually produced levels');
});
for (const features of [[], ['float32-filterable']]) test(`integer compute samplers stay non-filtering with features ${features}`, t => {
  const f = rig(t, {features}); f.texture.type = 'u32';
  const sampler = f.storage.captureBinding({texture: f.texture, isSampler: true});
  assert.equal(f.storage.layout(sampler).sampler.type, 'non-filtering');
  assert.equal(f.storage.resolve(sampler).minFilter, 'nearest');
  assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_TEXTURE'}, 'graphics still excludes integer samples');
});
test('filterable RGBA8 stays compatible with a filtering layout even for nearest filters', t => {
  const f = rig(t), d = f.compile(), snapshots = f.capture(d);
  assert.equal(d.groups[0].entries[0].sampler.type, 'filtering');
  assert.equal(f.storage.layout(snapshots[0]).sampler.type, 'filtering');
  assert.equal(f.storage.resolve(snapshots[0]).minFilter, 'nearest');
});
test('producer validation failures are not bypassed by a later graphics consumer', async t => {
  const f = rig(t), snapshots = f.capture(f.compile());
  const entry = f.storage.capture(f.texture), error = new Error('producer validation failed');
  f.storage.withTexture(entry, () => {}, f.storage.captureBinding({texture: f.texture,
    isSampledTexture: true, store: true, access: 'writeOnly'}), {validation: Promise.reject(error)});
  await assert.rejects(f.storage.whenIdle(), error);
  assert.throws(() => f.storage.resolve(snapshots[1]), error);
  assert.equal(f.storage.allocatedBytes, 0);
});
test('graphics preparation never modifies source texture pixels, identity, versions or ownership flags', t => {
  const f = rig(t), texture = f.texture;
  const before = {id: texture.id, uuid: texture.uuid, source: texture.source, image: texture.image,
    version: texture.version, sourceVersion: texture.source.version, storage: texture.isStorageTexture,
    renderTarget: texture.isRenderTargetTexture, keys: Object.keys(texture)};
  const snapshots = f.capture(f.compile()); f.storage.resolve(snapshots[1]);
  assert.deepEqual({id: texture.id, uuid: texture.uuid, source: texture.source, image: texture.image,
    version: texture.version, sourceVersion: texture.source.version, storage: texture.isStorageTexture,
    renderTarget: texture.isRenderTargetTexture, keys: Object.keys(texture)}, before);
  assert.equal(texture.image.data, undefined);
});


function volumeRig(t, options) {
  const f = rig(t, options);
  f.texture = new Storage3DTexture(); f.node = new Texture3DNode(f.texture);
  f.material.colorNode = f.node;
  return f;
}
// Exercise the production compiler's descriptor/capture path and the existing
// storage owner, not a parallel volume uploader. These are recording-device
// tests: the writes below stand in for an earlier producer, not executed WGSL.
for (const [format, type, channels] of formats) for (const stage of [1, 2, 3]) for (const sampler of [false, true]) {
  test(`volume ${format}, visibility ${stage}, sampler ${sampler}: one compute/graphics allocation`, t => {
    const f = volumeRig(t); f.texture.type = type; f.texture.format = channels;
    f.node.stage = stage; f.node.sampler = sampler;
    const d = f.compile(), snapshots = f.capture(d), entries = d.groups[0].entries;
    assert.equal(entries.length, sampler ? 2 : 1);
    const sample = entries.find(entry => entry.texture);
    assert.deepEqual(sample.texture, {sampleType: type === 'f32' ? 'unfilterable-float' : 'float',
      viewDimension: '3d', multisampled: false});
    snapshots.forEach((snapshot, i) => assert.deepEqual(f.storage.layout(snapshot),
      entries[i].texture ? {texture: entries[i].texture} : {sampler: entries[i].sampler}));
    for (const entry of entries) assert.equal(entry.visibility, stage);
    assert.equal(f.device.textures.length, 0, 'admission and capture never allocate an image');
    const write = f.storage.captureBinding({texture: f.texture, isSampledTexture: true, store: true, access: 'writeOnly'});
    const producer = f.storage.resolve(write).texture; producer.pixels.fill(43); f.storage.written([write]);
    f.storage.validateDispatch(snapshots);
    const consumer = f.storage.resolve(snapshots.find(value => value.kind === 'sampled'));
    assert.equal(consumer.texture, producer); assert.equal(consumer.options.dimension, '3d');
    assert.equal(producer.descriptor.dimension, '3d'); assert.deepEqual(producer.descriptor.size, [4, 4, 3]);
    assert.ok(consumer.texture.pixels.every(value => value === 43));
    assert.equal(f.compile(), d, 'GPU content changes do not recompile source graphs');
    assert.equal(f.device.textures.length, 1); assert.equal(f.device.events.length, 0);
    assert.equal(f.texture.image.data, undefined, 'no CPU pixel shadow');
    assert.equal(f.device.samplers.length, 0, 'resolving a sampled view does not allocate a sampler');
  });
}
test('volume wraps retain capture-time R coordinates and reuse the shader', t => {
  const f = volumeRig(t), d = f.compile(), first = f.capture(d);
  f.texture.wrapR = 'repeat'; f.texture.wrapS = 'mirror';
  const second = f.capture(d); assert.equal(f.compile(), d);
  assert.equal(f.storage.resolve(first[0]).addressModeW, 'clamp-to-edge');
  assert.equal(f.storage.resolve(second[0]).addressModeW, 'repeat');
  assert.equal(f.storage.resolve(second[0]).addressModeU, 'mirror-repeat');
  assert.equal(f.storage.resolve(first[1]), f.storage.resolve(second[1]));
});
test('compatible volume replacement retains earlier captured images and sampler state', t => {
  const f = volumeRig(t), d = f.compile(), first = f.capture(d), replacement = new Storage3DTexture();
  replacement.wrapR = 'mirror'; f.node.value = replacement;
  assert.equal(f.compile(), d); const second = f.capture(d);
  const a = f.storage.resolve(first[1]), b = f.storage.resolve(second[1]);
  assert.notEqual(a.texture, b.texture); a.texture.pixels.fill(17); b.texture.pixels.fill(91);
  assert.equal(f.storage.resolve(first[1]).texture.pixels[0], 17);
  assert.equal(f.storage.resolve(second[1]).texture.pixels[0], 91);
  assert.equal(f.storage.resolve(first[0]).addressModeW, 'clamp-to-edge');
  assert.equal(f.storage.resolve(second[0]).addressModeW, 'mirror-repeat');
});
test('queued volume reads observe preceding producers, not a capture-time copy', t => {
  const f = volumeRig(t), d = f.compile(), snapshots = f.capture(d), seen = [];
  const write = f.storage.captureBinding({texture: f.texture, isSampledTexture: true, store: true, access: 'writeOnly'});
  for (const value of [5, 123, 201]) {
    f.storage.resolve(write).texture.pixels.fill(value); f.storage.written([write]);
    f.storage.validateDispatch(snapshots); seen.push(f.storage.resolve(snapshots[1]).texture.pixels[0]);
  }
  assert.deepEqual(seen, [5, 123, 201]); assert.equal(f.device.textures.length, 1);
  assert.equal(f.device.events.length, 0, 'no added copy, submission or fence');
});
test('volume texture aliases rebuild only when their binding partition changes', t => {
  const f = volumeRig(t), sibling = new Texture3DNode(f.texture);
  f.material.colorNode = new Node([f.node, sibling]); const d = f.compile();
  assert.equal(d.groups[0].entries.length, 2); sibling.value = new Storage3DTexture();
  assert.throws(() => f.owner.captureDraw(d), {code: 'THREE_NODE_PROGRAM_CHANGED'});
  const next = f.compile(); assert.notEqual(next, d); assert.equal(next.groups[0].entries.length, 4);
});
for (const initialVolume of [false, true]) test(`2D/3D dimension change from volume=${initialVolume} cannot reuse stale bindings`, t => {
  const f = initialVolume ? volumeRig(t) : rig(t), d = f.compile();
  // Keep the same node identity to expose a missing dimension cache key.
  // A real source node's constructor must also match at the next compile.
  f.node.value = initialVolume ? new StorageTexture() : new Storage3DTexture();
  assert.throws(() => f.owner.captureDraw(d), {code: 'THREE_NODE_PROGRAM_CHANGED'});
  assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_TEXTURE'});
  f.material.colorNode = initialVolume ? new TextureNode(f.node.value) : new Texture3DNode(f.node.value);
  const next = f.compile(); assert.notEqual(next, d);
  assert.equal(next.groups[0].entries[1].texture.viewDimension, initialVolume ? '2d' : '3d');
});
for (const [name, change, code = 'THREE_NODE_PROGRAM_TEXTURE'] of [
  ['ordinary TextureNode', f => { f.material.colorNode = new TextureNode(f.texture); }],
  ['forged Texture3DNode flag', f => { f.material.colorNode = Object.assign(new TextureNode(f.texture), {isTexture3DNode: true}); }],
  ['subclassed Texture3DNode', f => { f.material.colorNode = new (class extends Texture3DNode {})(f.texture); }],
  ['2D value in Texture3DNode', f => { f.node.value = new StorageTexture(); }],
  ['array value in Texture3DNode', f => { f.node.value = new StorageArrayTexture(); }],
  ['array-layer coordinate', f => { f.node.depthNode = new Node(); }],
  ['texture gather', f => { f.node.gatherNode = new Node(); }],
  ['depth comparison', f => { f.node.isSampleCompare = () => true; }],
  ['graphics storage-store', f => { f.node.isStorageTextureNode = true; }],
  ['integer samples', f => { f.texture.type = 'u32'; }],
  ['CPU Data3D ownership', f => { f.texture.isStorageTexture = false; f.texture.isData3DTexture = true; }],
  ['2D material map', f => { f.material.map = f.texture; }],
  ['missing shared owner', f => { delete f.renderer._getSampledTextureInputs; }],
  ['missing owner layout', f => { f.shared.layoutOf = () => null; }],
  ['wrong owner dimension', f => { f.shared.layoutOf = () => ({texture: {sampleType: 'float', viewDimension: '2d', multisampled: false}}); }],
  ['multisampling', f => { f.renderer.backend.utils.getTextureSampleData = () => ({primarySamples: 4}); }],
  ['CPU shadow', f => { f.texture.image.data = new Uint8Array(192); }, 'THREE_STORAGE_TEXTURE_FORMAT'],
  ['nonlinear storage', f => { f.texture.colorSpace = 'srgb'; }, 'THREE_STORAGE_TEXTURE_FORMAT'],
  ['zero depth', f => { f.texture.image.depth = 0; }, 'THREE_STORAGE_TEXTURE_SHAPE'],
  ['fractional depth', f => { f.texture.image.depth = 1.5; }, 'THREE_STORAGE_TEXTURE_SHAPE'],
]) test(`volume admission rejects ${name} before callbacks and allocation`, t => {
  const f = volumeRig(t); let calls = 0; f.node.before = () => calls++; change(f);
  assert.throws(f.compile, {code}); assert.equal(calls, 0); assert.equal(f.renderer.builds, 0);
  assert.equal(f.device.textures.length, 0);
});
for (const axis of ['width', 'height', 'depth']) test(`volume ${axis} honors the 3D device limit`, t => {
  const f = volumeRig(t); f.texture.image[axis] = 33;
  const snapshots = f.capture(f.compile());
  assert.throws(() => f.storage.resolve(snapshots[1]), {code: 'THREE_STORAGE_TEXTURE_LIMIT'});
  assert.equal(f.device.textures.length, 0);
});
test('volume byte budget accounts for depth, not one 2D slice', t => {
  const f = volumeRig(t, {maxBytes: 191}), snapshots = f.capture(f.compile());
  assert.throws(() => f.storage.resolve(snapshots[1]), {code: 'THREE_STORAGE_TEXTURE_BUDGET'});
  assert.equal(f.device.textures.length, 0);
});
for (const change of [t => { t.image.depth = 4; }, t => t.dispose(),
  t => { t.type = 'f16'; }, t => { t.generateMipmaps = true; }]) {
  test(`captured volume generations cannot be reused after ${change}`, t => {
    const f = volumeRig(t), snapshots = f.capture(f.compile()); change(f.texture);
    assert.throws(() => f.storage.validateDispatch(snapshots), {code: 'THREE_STORAGE_TEXTURE_STALE'});
    assert.equal(f.device.textures.length, 0);
  });
}
for (const auto of [false, true, undefined]) test(`volume mip ownership remains shared, auto=${auto}`, t => {
  const f = volumeRig(t); f.texture.generateMipmaps = true; f.texture.mipmapsAutoUpdate = auto;
  f.texture.image = {width: 9, height: 5, depth: 3};
  const snapshots = f.capture(f.compile());
  const write = f.storage.captureBinding({texture: f.texture, isSampledTexture: true, store: true, access: 'writeOnly'});
  const native = f.storage.resolve(write).texture; f.storage.written([write]);
  const count = f.device.events.length; assert.equal(count, auto ? 1 : 0);
  if (auto) assert.equal(f.device.events[0].descriptor.label, 'f3d-storage-volume-mips');
  assert.equal(f.storage.resolve(snapshots[1]).texture, native);
  assert.equal(f.device.events.length, count, 'sampling does not regenerate a current mip chain');
  assert.equal(f.device.textures.length, 1); assert.equal(native.descriptor.mipLevelCount, 4);
});
for (const features of [[], ['float32-filterable']]) test(`volume float32 filtering follows features ${features}`, t => {
  const f = volumeRig(t, {features}); f.texture.type = 'f32'; f.texture.minFilter = f.texture.magFilter = 'linear';
  if (!features.length) {
    f.node.levelNode = new Node();
    assert.throws(f.compile, {code: 'THREE_NODE_PROGRAM_TEXTURE'}); assert.equal(f.renderer.builds, 0);
    f.node.levelNode = null;
    return checkFloatLoads(f, new T.Storage3DTexture());
  }
  const d = f.compile(), snapshots = f.capture(d);
  assert.equal(d.groups[0].entries[0].sampler.type, 'filtering');
  assert.equal(f.storage.resolve(snapshots[0]).minFilter, 'linear');
});
test('a volume graphics reader cannot share a dispatch usage scope with its writer', t => {
  const f = volumeRig(t), snapshots = f.capture(f.compile());
  const write = f.storage.captureBinding({texture: f.texture, isSampledTexture: true, store: true, access: 'writeOnly'});
  assert.throws(() => f.storage.validateDispatch([...snapshots, write]), {code: 'THREE_STORAGE_TEXTURE_FEEDBACK'});
});
test('a volume consumer preserves producer validation failures', async t => {
  const f = volumeRig(t), snapshots = f.capture(f.compile()), error = new Error('volume producer failed');
  const write = f.storage.captureBinding({texture: f.texture, isSampledTexture: true, store: true, access: 'writeOnly'});
  f.storage.withTexture(write.entry, () => {}, write, {validation: Promise.reject(error)});
  await assert.rejects(f.storage.whenIdle(), error);
  assert.throws(() => f.storage.resolve(snapshots[1]), error); assert.equal(f.storage.allocatedBytes, 0);
});
test('device loss invalidates captured volumes', async t => {
  const f = volumeRig(t), snapshots = f.capture(f.compile()); f.device.lose({message: 'volume lost'}); await Promise.resolve();
  assert.throws(() => f.storage.resolve(snapshots[1]), {code: 'THREE_STORAGE_TEXTURE_DEVICE_LOST'});
});


test('volume sampler capture rejects invalid wrapR before GPU allocation', t => {
  const f = volumeRig(t), descriptor = f.compile();
  f.texture.wrapR = 'invalid';
  assert.throws(() => f.capture(descriptor), {code: 'THREE_STORAGE_TEXTURE_SAMPLER'});
  assert.equal(f.device.textures.length, 0);
});
