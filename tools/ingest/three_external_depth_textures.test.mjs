/** Caller-owned depth GPUTexture imports through the real owners and renderer.
 * Pinned source lifecycle and recorded WGSL/bindings, not browser pixel parity. */
import test from 'node:test';
import assert from 'node:assert/strict';
import * as T from '../../upstream/three.js/build/three.webgpu.js';
import Textures from '../../upstream/three.js/src/renderers/common/Textures.js';
import {createGpuThreeTextures, inspectThreeTexture} from './three_textures.mjs';
import {createThreeComputeTextures} from './three_compute_textures.mjs';
import {createThreeStorageTextures} from './three_storage_textures.mjs';
import {createWebGPURendererClass} from './three_renderer.mjs';
import {textureDevice} from './fixtures/gpu_texture_device.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';

function image(options = {}) {
  return {width: 8, height: 4, depthOrArrayLayers: 1, mipLevelCount: 3, sampleCount: 1,
    dimension: '2d', format: 'rgba8unorm', usage: 4, destroyed: 0, views: [], ...options,
    createView(descriptor = {}) {
      if (this.viewError) throw this.viewError;
      const view = {texture: this, ...descriptor}; this.views.push(view); return view;
    }, destroy() { this.destroyed++; }};
}
const sampled = texture => ({texture, isSampledTexture: true});
function depthTexture(native) {
  // ExternalTexture selects its shader value through the same public flags
  // as DepthTexture; the native image remains authoritative for storage.
  return Object.assign(new T.ExternalTexture(native), {isDepthTexture: true,
    format: T.DepthFormat, type: {depth16unorm: T.UnsignedShortType,
      depth24plus: T.UnsignedIntType, depth32float: T.FloatType}[native.format],
    compareFunction: null, minFilter: T.LinearFilter, magFilter: T.LinearFilter,
    generateMipmaps: false, flipY: false});
}
function fixture(t, limits = {}) {
  const device = textureDevice(); device.features = new Set();
  let pool;
  const storage = createThreeStorageTextures(T, {getDevice: () => device});
  const inputs = createThreeComputeTextures({storage, ...limits,
    poolFactory: options => pool = createGpuThreeTextures(device, {three: T, nativeMedia: true, ...options})});
  t.after(() => { inputs.dispose(); storage.dispose(); });
  return {device, inputs, get pool() { return pool; }};
}

function rendererFixture(t) {
  const device = geometryDevice(), textures = [], computes = [], copies = [];
  // r186 caches this source-builder availability across renderers in a realm.
  // Keep the sampler-positive proofs in a separate test file from nonfilterable
  // color imports so their first source build has the required capability.
  device.features = new Set(['float32-filterable']); Object.assign(device.limits, {maxTextureDimension2D: 8192, maxBindingsPerBindGroup: 1000});
  device.createTexture = descriptor => {
    const native = image({...descriptor, width: descriptor.size.width ?? descriptor.size[0],
      height: descriptor.size.height ?? descriptor.size[1], mipLevelCount: descriptor.mipLevelCount ?? 1});
    textures.push(native); return native;
  };
  device.createSampler = descriptor => ({...descriptor}); device.queue.writeTexture = () => assert.fail('unexpected image upload');
  device.createComputePipeline = descriptor => ({...descriptor, getBindGroupLayout: () => ({})});
  device.createComputePipelineAsync = async descriptor => device.createComputePipeline(descriptor);
  const encode = device.createCommandEncoder;
  device.createCommandEncoder = () => {
    const encoder = encode(), passes = [];
    return {...encoder, copyTextureToTexture(source, destination, size) { copies.push({source, destination, size}); }, beginComputePass() {
      const pass = {draws: [], groups: new Map(), dispatches: []}; passes.push(pass); computes.push(pass);
      return {setPipeline(pipeline) { pass.pipeline = pipeline; }, setBindGroup(index, group) { pass.groups.set(index, group); },
        dispatchWorkgroups(...size) { pass.dispatches.push(size); }, end() {}};
    }, finish: () => [...encoder.finish(), ...passes]};
  };
  let configured;
  const canvas = {width: 16, height: 16, style: {}, getContext: () => ({configure(value) { configured = value; }, unconfigure() {},
    getCurrentTexture: () => device.createTexture({size: [16, 16], format: configured.format, usage: configured.usage})})};
  const Renderer = createWebGPURendererClass(T), renderer = new Renderer({canvas, device});
  renderer.outputColorSpace = T.LinearSRGBColorSpace;
  t.after(() => renderer.dispose()); return {renderer, device, textures, computes, copies};
}

test('pinned external depth imports preserve native storage and distinguish ordinary from comparison samplers', () => {
  const native = image({format: 'depth32float', mipLevelCount: 1}), texture = depthTexture(native);
  texture.compareFunction = T.LessEqualCompare;
  const backend = new T.WebGPUBackend(), device = textureDevice(); backend.device = device;
  const source = new Textures({}, backend, {createTexture() {}, destroyTexture() {}});
  source.updateTexture(texture); assert.equal(backend.get(texture).texture, native);
  for (const comparison of [false, true]) {
    const binding = {texture, textureNode: {isSampleCompare: () => comparison}};
    backend.updateSampler(binding);
    const sampler = backend.get(binding).sampler;
    assert.equal(sampler.minFilter, comparison ? 'linear' : 'nearest');
    assert.equal(sampler.magFilter, comparison ? 'linear' : 'nearest');
    assert.equal(sampler.compare, comparison ? 'less-equal' : undefined);
  }
  const replacement = image({format: 'depth32float', mipLevelCount: 1}); texture.sourceTexture = replacement;
  source.updateTexture(texture); assert.equal(backend.get(texture).texture, native);
  texture.needsUpdate = true; source.updateTexture(texture); assert.equal(backend.get(texture).texture, replacement);
  texture.dispose(); assert.equal(native.destroyed + replacement.destroyed, 0); assert.equal(device.textures.length, 0);
});

test('external depth pool reimports requested versions without uploading or destroying either caller image', async t => {
  const device = textureDevice(), pool = createGpuThreeTextures(device, {three: T, nativeMedia: true});
  t.after(() => pool.dispose());
  for (const format of ['depth16unorm', 'depth24plus', 'depth32float']) {
    const first = image({format, mipLevelCount: 1}), next = image({format, mipLevelCount: 1, width: 16});
    const texture = depthTexture(first);
    pool.prepare([texture]); assert.equal(pool.nativeTexture(texture), first);
    texture.sourceTexture = next; pool.prepare([texture]); assert.equal(pool.nativeTexture(texture), first);
    texture.needsUpdate = true; pool.prepare([texture]); assert.equal(pool.nativeTexture(texture), next);
    assert.equal(pool.inspect(texture).width, 16); texture.dispose();
    assert.equal(first.destroyed + next.destroyed, 0);
  }
  await pool.whenIdle();
  assert.equal(device.textures.length, 0); assert.equal(device.textureWrites.length, 0);
  assert.equal(pool.diagnostics.textureBytes, 0);
});

test('external depth reads share caller storage with binding-specific raw and comparison sampler histories', async t => {
  const f = fixture(t);
  for (const format of ['depth16unorm', 'depth24plus', 'depth32float']) {
    const native = image({format, mipLevelCount: 1}), texture = depthTexture(native);
    texture.compareFunction = T.LessEqualCompare;
    const shape = inspectThreeTexture(texture, T, {nativeMedia: true});
    assert.equal(shape.sampleType, 'depth'); assert.equal(shape.format, format); assert.equal(shape.bytes, 0);
    const read = f.inputs.captureBinding(sampled(texture));
    const identity = {}, comparison = {texture, isSampler: true, comparison: true, samplerIdentity: identity};
    const raw = f.inputs.captureBinding({texture, isSampler: true, samplerIdentity: {}});
    const shadow = f.inputs.captureBinding(comparison);
    assert.deepEqual(f.inputs.layout(read), {texture: {sampleType: 'depth', viewDimension: '2d', multisampled: false}});
    assert.deepEqual(f.inputs.layout(raw), {sampler: {type: 'non-filtering'}});
    assert.deepEqual(f.inputs.layout(shadow), {sampler: {type: 'comparison'}});
    assert.equal(f.inputs.resolve(read).texture, native);
    assert.equal(f.inputs.resolve(raw).minFilter, 'nearest'); assert.equal(f.inputs.resolve(raw).compare, undefined);
    assert.equal(f.inputs.resolve(shadow).minFilter, 'linear'); assert.equal(f.inputs.resolve(shadow).compare, 'less-equal');
    texture.compareFunction = T.GreaterCompare; texture.minFilter = T.NearestFilter;
    const unchanged = f.inputs.captureBinding(comparison);
    const updated = f.inputs.captureBinding({...comparison, samplerIdentity: {}});
    assert.equal(f.inputs.resolve(unchanged), f.inputs.resolve(shadow));
    assert.equal(f.inputs.resolve(updated).compare, 'greater'); assert.equal(f.inputs.resolve(updated).minFilter, 'nearest');
    const replacement = image({format, mipLevelCount: 1}); texture.sourceTexture = replacement;
    const retained = f.inputs.captureBinding(sampled(texture)); assert.equal(f.inputs.resolve(retained).texture, native);
    texture.needsUpdate = true;
    const next = f.inputs.captureBinding(sampled(texture)); assert.equal(f.inputs.resolve(next).texture, replacement);
    assert.equal(f.inputs.resolve(read).texture, native); assert.equal(f.inputs.resolve(retained).texture, native);
    const newShadow = f.inputs.captureBinding(comparison); assert.equal(f.inputs.resolve(newShadow).compare, 'greater');
    texture.dispose(); assert.throws(() => f.inputs.resolve(read), /STALE/);
    assert.throws(() => f.inputs.resolve(next), /STALE/);
    const reopened = f.inputs.captureBinding(sampled(texture)); assert.equal(f.inputs.resolve(reopened).texture, replacement);
    for (const lease of [read, raw, shadow, unchanged, updated, retained, next, newShadow, reopened]) f.inputs.release(lease);
    texture.dispose(); assert.equal(native.destroyed + replacement.destroyed, 0);
  }
  await f.inputs.whenIdle();
  assert.equal(f.device.textures.length, 0); assert.equal(f.device.textureWrites.length, 0);
  assert.equal(f.device.externalCopies.length, 0); assert.equal(f.device.mipPasses.length, 0);
});

test('external depth rejects incompatible metadata, unsupported shapes and color-copy routes before native work', t => {
  const f = fixture(t);
  for (const change of [{isDepthTexture: false}, {type: T.UnsignedByteType}, {format: T.DepthStencilFormat},
    {colorSpace: T.SRGBColorSpace}, {normalized: true}, {compareFunction: 0}]) {
    const texture = Object.assign(depthTexture(image({format: 'depth32float', mipLevelCount: 1})), change);
    assert.throws(() => f.inputs.captureBinding(sampled(texture)), /THREE_(?:COMPUTE_)?TEXTURE_(?:FORMAT|SAMPLER)/);
  }
  for (const change of [{sampleCount: 4}, {depthOrArrayLayers: 2}, {dimension: '3d'}, {usage: 16},
    {mipLevelCount: 2}, {format: 'depth24plus-stencil8'}, {format: 'depth32float-stencil8'}]) {
    const native = image({format: 'depth32float', mipLevelCount: 1, ...change}), texture = depthTexture(native);
    assert.throws(() => f.inputs.captureBinding(sampled(texture)), /THREE_(?:COMPUTE_)?TEXTURE_(?:SOURCE|FORMAT)/);
    assert.equal(native.destroyed, 0);
  }
  const texture = depthTexture(image({format: 'depth32float', mipLevelCount: 1, usage: 7}));
  assert.throws(() => f.inputs.captureBinding({texture, isSampler: true, comparison: true}), /SAMPLER/);
  assert.throws(() => f.inputs.captureCopyDestination(texture), /COPY/);
  const read = f.inputs.captureBinding(sampled(texture));
  assert.throws(() => f.inputs.copyShape(read), /COPY/); f.inputs.release(read); texture.dispose();
  assert.equal(f.device.textures.length, 0); assert.equal(f.device.samplers.length, 0);
});

for (const format of ['depth16unorm', 'depth24plus', 'depth32float'])
test(`${format} external depth shares native graphics comparisons and compute texel reads`, async t => {
  const f = rendererFixture(t), native = image({format, mipLevelCount: 1}), texture = depthTexture(native), N = T.TSL;
  texture.compareFunction = T.LessEqualCompare;
  const material = new T.MeshBasicNodeMaterial();
  material.colorNode = N.vec3(N.texture(texture));
  const object = new T.Mesh(new T.PlaneGeometry(), material), scene = new T.Scene(); scene.add(object);
  const camera = new T.PerspectiveCamera(50, 1, .1, 20); camera.position.z = 4;
  const output = new T.StorageBufferAttribute(1, 1), values = N.storage(output, 'float', 1);
  const kernel = N.Fn(() => { values.element(0).assign(N.textureLoad(texture, N.ivec2(0))); })().compute(1);
  t.after(() => { kernel.dispose(); texture.dispose(); object.geometry.dispose(); material.dispose(); });
  await f.renderer.init(); f.renderer.initTexture(texture);
  await f.renderer.renderAsync(scene, camera);
  const rawSource = new T.WGSLNodeBuilder(object, f.renderer); rawSource.scene = scene; rawSource.camera = camera; rawSource.build();
  material.colorNode = N.vec3(N.texture(texture).compare(.5)); material.needsUpdate = true;
  await f.renderer.renderAsync(scene, camera); await f.renderer.computeAsync(kernel); await f.renderer.waitForGPU();
  const draws = f.device.snapshots.flat().filter(draw => draw.pipeline.vertex.entryPoint === 'main');
  assert.equal(draws.length, 2); assert.equal(f.computes.length, 1);
  const resources = groups => [...groups.values()].flatMap(value => (value.group ?? value).entries.map(entry => entry.resource));
  const bindings = resources(draws[0].groups), read = bindings.find(resource => resource?.texture === native);
  assert.ok(read); assert.equal(resources(f.computes[0].groups).find(resource => resource?.texture === native), read);
  const compared = resources(draws[1].groups);
  assert.equal(compared.find(resource => resource?.texture === native), read);
  assert.ok(compared.some(resource => resource?.compare === 'less-equal' && resource.minFilter === 'linear'));
  assert.ok(bindings.some(resource => resource?.compare === undefined && resource?.minFilter === 'nearest'));
  const rawFragment = draws[0].pipeline.fragment.module.code, fragment = draws[1].pipeline.fragment.module.code;
  const compute = f.computes[0].pipeline.compute.module.code;
  assert.match(fragment, /texture_depth_2d/); assert.match(fragment, /textureSampleCompare\(/);
  assert.match(rawFragment, /textureSample\(/); assert.match(compute, /texture_depth_2d/); assert.match(compute, /textureLoad\(/);
  const source = new T.WGSLNodeBuilder(object, f.renderer); source.scene = scene; source.camera = camera; source.build();
  const canonical = code => code.replace(/nodeUniform\d+/g, 'nodeUniform');
  assert.equal(canonical(rawFragment), canonical(rawSource.fragmentShader));
  assert.equal(canonical(fragment), canonical(source.fragmentShader));
  const sourceCompute = new T.WGSLNodeBuilder(null, f.renderer); sourceCompute.compute = kernel; sourceCompute.build();
  assert.equal(canonical(compute), canonical(sourceCompute.computeShader));
  assert.equal(f.renderer._getSampledTextureInputs().diagnostics.snapshotBytes, 0);
  assert.ok(!f.textures.includes(native)); f.renderer.dispose(); assert.equal(native.destroyed, 0);
});

test('FloatType external depth keeps texel loads when the pinned comparison sampler feature is unavailable', async t => {
  const f = rendererFixture(t), native = image({format: 'depth32float', mipLevelCount: 1}), texture = depthTexture(native), N = T.TSL;
  texture.compareFunction = T.LessEqualCompare;
  const material = new T.MeshBasicNodeMaterial(); material.colorNode = N.vec3(N.texture(texture).compare(.5));
  const object = new T.Mesh(new T.PlaneGeometry(), material), scene = new T.Scene(); scene.add(object);
  const camera = new T.PerspectiveCamera(50, 1, .1, 20); camera.position.z = 4;
  t.after(() => { texture.dispose(); object.geometry.dispose(); material.dispose(); });
  f.device.features.delete('float32-filterable');
  await f.renderer.init();
  assert.throws(() => f.renderer.render(scene, camera), /external depth comparisons require float32-filterable/);
  assert.equal(f.device.submissions.length, 0);
  // Source gather comparisons explicitly request a sampler even when its
  // ordinary FloatType sample path cannot declare one.
  material.colorNode = N.vec3(N.texture(texture).compare(.5).gather()); material.needsUpdate = true;
  await f.renderer.renderAsync(scene, camera);
  const gathered = f.device.snapshots.flat().find(draw => draw.pipeline.vertex.entryPoint === 'main');
  assert.match(gathered.pipeline.fragment.module.code, /textureGatherCompare\(/);
  assert.match(gathered.pipeline.fragment.module.code, /sampler_comparison/);
  const sampler = [...gathered.groups.values()].flatMap(value => value.group.entries)
    .find(entry => entry.resource?.compare === 'less-equal');
  assert.ok(sampler); assert.equal(sampler.resource.minFilter, 'linear');
  texture.compareFunction = null; texture.minFilter = texture.magFilter = T.NearestFilter;
  material.colorNode = N.vec3(N.textureLoad(texture, N.ivec2(0))); material.needsUpdate = true;
  await f.renderer.renderAsync(scene, camera); await f.renderer.waitForGPU();
  const draw = f.device.snapshots.flat().filter(draw => draw.pipeline.vertex.entryPoint === 'main').at(-1);
  assert.match(draw.pipeline.fragment.module.code, /texture_depth_2d/);
  assert.match(draw.pipeline.fragment.module.code, /textureLoad\(/);
  assert.doesNotMatch(draw.pipeline.fragment.module.code, /textureSample|:\s*sampler/);
  f.renderer.dispose(); assert.equal(native.destroyed, 0);
});

test('queued external depth frames retain their captured image when needsUpdate imports a new native generation', async t => {
  const f = rendererFixture(t), first = image({format: 'depth24plus', mipLevelCount: 1});
  const next = image({format: 'depth24plus', mipLevelCount: 1}), texture = depthTexture(first), N = T.TSL;
  const material = new T.MeshBasicNodeMaterial(); material.colorNode = N.vec3(N.textureLoad(texture, N.ivec2(0)));
  const object = new T.Mesh(new T.PlaneGeometry(), material), scene = new T.Scene(); scene.add(object);
  const camera = new T.PerspectiveCamera(50, 1, .1, 20); camera.position.z = 4;
  let resume;
  const blocked = new Promise(resolve => { resume = resolve; });
  t.after(() => { resume(); texture.dispose(); object.geometry.dispose(); material.dispose(); });
  await f.renderer.init();
  f.renderer._enqueue({transfer: true, awaitSubmission: true, issue: () => blocked, resolve() {}, reject: assert.fail});
  f.renderer.render(scene, camera);
  texture.sourceTexture = next; texture.needsUpdate = true; f.renderer.render(scene, camera);
  assert.equal(f.device.submissions.length, 0); resume();
  while (f.renderer._drain) await f.renderer._drain;
  await f.renderer.waitForGPU();
  const draws = f.device.snapshots.flat().filter(draw => draw.pipeline.vertex.entryPoint === 'main');
  assert.equal(draws.length, 2);
  for (const [index, native] of [first, next].entries()) {
    const resources = [...draws[index].groups.values()].flatMap(value => value.group.entries.map(entry => entry.resource));
    assert.ok(resources.some(resource => resource?.texture === native));
  }
  f.renderer.dispose(); assert.equal(first.destroyed + next.destroyed, 0);
});
