/** Caller-owned GPUTexture imports through the real texture owners and renderer.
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
function fixture(t, limits = {}) {
  const device = textureDevice(); device.features = new Set();
  let pool;
  const storage = createThreeStorageTextures(T, {getDevice: () => device});
  const inputs = createThreeComputeTextures({storage, ...limits,
    poolFactory: options => pool = createGpuThreeTextures(device, {three: T, nativeMedia: true, ...options})});
  t.after(() => { inputs.dispose(); storage.dispose(); });
  return {device, inputs, get pool() { return pool; }};
}

test('pinned external import preserves its native handle until dispose, without upload or ownership transfer', () => {
  const first = image(), second = image(), texture = new T.ExternalTexture(first), backend = new T.WebGPUBackend();
  const source = new Textures({}, backend, {createTexture() {}, destroyTexture() {}});
  let callbacks = 0; texture.onUpdate = () => callbacks++;
  source.updateTexture(texture);
  assert.equal(backend.get(texture).texture, first);
  texture.sourceTexture = second; source.updateTexture(texture);
  assert.equal(backend.get(texture).texture, first);
  texture.needsUpdate = true;
  assert.throws(() => source.updateTexture(texture), /Texture already initialized/);
  texture.dispose(); source.updateTexture(texture);
  assert.equal(backend.get(texture).texture, second);
  texture.dispose(); assert.equal(callbacks, 0);
  assert.equal(first.destroyed + second.destroyed, 0);
});

test('native pool borrows all authored mips without allocating, uploading, generating or destroying pixels', async t => {
  const device = textureDevice(), native = image(), texture = new T.ExternalTexture(native);
  const pool = createGpuThreeTextures(device, {three: T, nativeMedia: true}); t.after(() => pool.dispose());
  let callbacks = 0; texture.onUpdate = () => callbacks++;
  pool.prepare([texture]); await pool.whenIdle();
  assert.equal(pool.nativeTexture(texture), native);
  assert.equal(pool.binding(texture).view.texture, native);
  assert.equal(pool.inspect(texture).levels, 3);
  assert.equal(texture.image, null); assert.equal(texture.version, 0);
  assert.equal(callbacks, 0); assert.equal(pool.diagnostics.allocations, 0);
  assert.equal(pool.diagnostics.uploads, 0); assert.equal(pool.diagnostics.textureBytes, 0);
  assert.deepEqual([device.textures.length, device.textureWrites.length, device.externalCopies.length, device.mipPasses.length], [0, 0, 0, 0]);
  const replacement = image(); texture.sourceTexture = replacement;
  pool.prepare([texture]); assert.equal(pool.nativeTexture(texture), native);
  texture.needsUpdate = true;
  assert.throws(() => pool.prepare([texture]), {code: 'THREE_TEXTURE_INITIALIZED'});
  texture.dispose(); pool.prepare([texture]); assert.equal(pool.nativeTexture(texture), replacement);
  pool.retain([]); pool.dispose(); assert.equal(native.destroyed + replacement.destroyed, 0);
});

test('queued graphics and compute leases retain the captured external handle and share one residency', t => {
  const f = fixture(t), first = image(), second = image(), texture = new T.ExternalTexture(first);
  const a = f.inputs.captureBinding(sampled(texture));
  texture.sourceTexture = second; texture.image = {width: 128, height: 128};
  const b = f.inputs.captureBinding(sampled(texture));
  assert.equal(f.inputs.resolve(a).texture, first); assert.equal(f.inputs.resolve(b), f.inputs.resolve(a));
  assert.equal(f.pool.diagnostics.resources, 1); assert.equal(f.inputs.diagnostics.snapshotBytes, 0);
  assert.equal(f.device.textures.length, 0); assert.equal(f.device.textureWrites.length, 0);
  texture.needsUpdate = true;
  assert.throws(() => f.inputs.captureBinding(sampled(texture)), {code: 'THREE_COMPUTE_TEXTURE_INITIALIZED'});
  // Already accepted uses retain their selected handle even after a later
  // invalid reinitialization request. Source disposal explicitly invalidates it.
  assert.equal(f.inputs.resolve(a).texture, first);
  texture.dispose(); assert.throws(() => f.inputs.resolve(a), /STALE/);
  const c = f.inputs.captureBinding(sampled(texture)); assert.equal(f.inputs.resolve(c).texture, second);
  for (const lease of [a, b, c]) f.inputs.release(lease);
  f.inputs.dispose(); assert.equal(first.destroyed + second.destroyed, 0);
});

test('external aliases keep their independent import lifetime and binding-specific sampler history', t => {
  const f = fixture(t), native = image(), first = new T.ExternalTexture(native), second = first.clone();
  const a = f.inputs.captureBinding(sampled(first)), b = f.inputs.captureBinding(sampled(second));
  assert.equal(f.inputs.resolve(a), f.inputs.resolve(b));
  const identity = {}, sampler = {texture: first, isSampler: true, samplerIdentity: identity};
  const before = f.inputs.captureBinding(sampler);
  first.minFilter = first.magFilter = T.NearestFilter;
  const existing = f.inputs.captureBinding(sampler), fresh = f.inputs.captureBinding({...sampler, samplerIdentity: {}});
  assert.equal(f.inputs.resolve(before).magFilter, 'linear');
  assert.equal(f.inputs.resolve(existing), f.inputs.resolve(before));
  assert.equal(f.inputs.resolve(fresh).magFilter, 'nearest');
  first.dispose(); assert.equal(f.inputs.resolve(b).texture, native);
  assert.throws(() => f.inputs.resolve(a), /STALE/);
  for (const lease of [a, b, before, existing, fresh]) f.inputs.release(lease);
  second.dispose(); assert.equal(native.destroyed, 0);
});

test('external imports validate source 2D sampling without adopting other native resource kinds', t => {
  for (const change of [{sampleCount: 4}, {dimension: '3d'}, {depthOrArrayLayers: 2}, {usage: 16}, {format: 'depth24plus'}, {format: 'rgba8uint'}]) {
    const texture = new T.ExternalTexture(image(change));
    assert.throws(() => inspectThreeTexture(texture, T, {nativeMedia: true}), /THREE_TEXTURE_(SOURCE|FORMAT)/);
  }
  assert.throws(() => inspectThreeTexture(new T.ExternalTexture(image()), T), {code: 'THREE_TEXTURE_SOURCE'});
  const float = new T.ExternalTexture(image({format: 'rgba32float'})); float.type = T.FloatType;
  assert.throws(() => inspectThreeTexture(float, T, {nativeMedia: true}), {code: 'THREE_TEXTURE_SAMPLER'});
  float.minFilter = float.magFilter = T.NearestFilter;
  assert.equal(inspectThreeTexture(float, T, {nativeMedia: true}).sampleType, 'unfilterable-float');
  const f = fixture(t), texture = new T.ExternalTexture(image());
  assert.throws(() => f.inputs.captureCopyDestination(texture), {code: 'THREE_COMPUTE_TEXTURE_COPY'});
  const lease = f.inputs.captureBinding(sampled(texture));
  assert.throws(() => f.inputs.copyShape(lease), {code: 'THREE_COMPUTE_TEXTURE_COPY'});
  f.inputs.release(lease); assert.equal(f.device.textures.length, 0);
});

test('failed view creation, capture rollback and device loss never destroy borrowed GPU textures', async t => {
  const f = fixture(t), native = image(), texture = new T.ExternalTexture(native);
  let abandoned;
  assert.throws(() => f.inputs.captureDispatch(() => {
    abandoned = f.inputs.captureBinding(sampled(texture)); throw new Error('cancel capture');
  }), /cancel capture/);
  assert.throws(() => f.inputs.resolve(abandoned), /STALE/);
  assert.equal(f.inputs.diagnostics.textures, 0);
  native.viewError = new Error('view failed');
  const lease = f.inputs.captureBinding(sampled(texture));
  assert.throws(() => f.inputs.resolve(lease), /view failed/);
  assert.equal(native.destroyed, 0); f.inputs.release(lease);
  const other = fixture(t), source = image(), accepted = other.inputs.captureBinding(sampled(new T.ExternalTexture(source)));
  other.inputs.resolve(accepted); other.device.lose();
  await assert.rejects(other.pool.whenIdle(), /LOST/);
  other.inputs.release(accepted); other.inputs.dispose(); assert.equal(source.destroyed, 0);
});

function rendererFixture(t) {
  const device = geometryDevice(), textures = [], computes = [], copies = [];
  device.features = new Set(); Object.assign(device.limits, {maxTextureDimension2D: 8192, maxBindingsPerBindGroup: 1000});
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

const copyBox = (x, y, width, height) => new T.Box2(new T.Vector2(x, y), new T.Vector2(x + width, y + height));
function copyTexture(native, {width = native.width, height = native.height} = {}) {
  const texture = new T.ExternalTexture(native);
  texture.image = {width, height}; texture.generateMipmaps = false;
  return texture;
}

test('public native copies write the caller image and preserve accepted import and alias identity', async t => {
  const f = rendererFixture(t), from = image({usage: 5}), to = image({usage: 6});
  const source = copyTexture(from, {width: 4, height: 2}), destination = copyTexture(to);
  const alias = copyTexture(to), inputs = f.renderer._getSampledTextureInputs;
  t.after(() => { source.dispose(); destination.dispose(); alias.dispose(); });
  await f.renderer.init();
  const allocated = f.textures.length;
  const owner = inputs.call(f.renderer), before = owner.captureBinding(sampled(alias));
  assert.equal(owner.resolve(before).texture, to);
  assert.equal(f.renderer.copyTextureToTexture(source, destination), undefined);
  assert.equal(f.copies.length, 1);
  assert.equal(f.copies[0].source.texture, from); assert.equal(f.copies[0].destination.texture, to);
  assert.deepEqual(f.copies[0].size, [4, 2, 1], 'public source metadata controls the default extent');
  assert.equal(owner.resolve(before).texture, to, 'a previously captured alias observes the same written image');
  destination.sourceTexture = image({usage: 6}); source.sourceTexture = image({usage: 5});
  f.renderer.copyTextureToTexture(source, destination, copyBox(1, 0, 1, 1), new T.Vector2(0, 0), 1, 2);
  assert.equal(f.copies[1].source.texture, from); assert.equal(f.copies[1].destination.texture, to);
  assert.equal(f.copies[1].source.mipLevel, 1); assert.equal(f.copies[1].destination.mipLevel, 2);
  assert.deepEqual(f.copies[1].source.origin, [1, 0, 0]);
  assert.equal(f.textures.length, allocated, 'no private copy image is allocated');
  assert.equal(owner.diagnostics.snapshotBytes, 0);
  owner.release(before); await f.renderer.waitForGPU(); f.renderer.dispose();
  assert.equal(from.destroyed + to.destroyed, 0);
});

test('external copy permissions, source metadata and same-native-image hazards fail before submission', async t => {
  const f = rendererFixture(t); await f.renderer.init();
  const allocated = f.textures.length;
  const native = image({usage: 7}), source = copyTexture(native), alias = copyTexture(native);
  const noRead = copyTexture(image({usage: 6})), noWrite = copyTexture(image({usage: 5}));
  const missingImage = new T.ExternalTexture(image({usage: 5}));
  t.after(() => { for (const texture of [source, alias, noRead, noWrite, missingImage]) texture.dispose(); });
  assert.throws(() => f.renderer.copyTextureToTexture(noRead, alias), /COPY_SRC/);
  assert.throws(() => f.renderer.copyTextureToTexture(source, noWrite), /COPY_DST/);
  assert.throws(() => f.renderer.copyTextureToTexture(missingImage, alias, copyBox(0, 0, 1, 1)), TypeError);
  assert.throws(() => f.renderer.copyTextureToTexture(source, alias, copyBox(0, 0, 1, 1), new T.Vector2(2, 0)),
    {code: 'THREE_STORAGE_COPY_FEEDBACK'});
  assert.equal(f.copies.length, 0); assert.equal(f.textures.length, allocated);
  f.renderer.copyTextureToTexture(source, alias, copyBox(0, 0, 1, 1), null, 0, 1);
  assert.equal(f.copies.length, 1, 'distinct native mip subresources can copy without a clone');
  assert.equal(f.copies[0].source.texture, f.copies[0].destination.texture);
  await f.renderer.waitForGPU();
});

test('queued external copies retain native endpoints and ranges, while disposal cancels pending uses', async t => {
  const f = rendererFixture(t); await f.renderer.init();
  const from = image({usage: 5}), to = image({usage: 6});
  const source = copyTexture(from), destination = copyTexture(to);
  t.after(() => { source.dispose(); destination.dispose(); });
  let resume;
  const blocked = new Promise(resolve => { resume = resolve; });
  f.renderer._enqueue({transfer: true, awaitSubmission: true, issue: () => blocked, resolve() {}, reject: assert.fail});
  const region = copyBox(1, 0, 2, 1), position = new T.Vector2(0, 1);
  f.renderer.copyTextureToTexture(source, destination, region, position, 1, 1);
  source.sourceTexture = image({usage: 5}); destination.sourceTexture = image({usage: 6});
  region.min.x = 99; position.y = 99;
  assert.equal(f.copies.length, 0); resume();
  while (f.renderer._drain) await f.renderer._drain;
  assert.equal(f.copies.length, 1);
  assert.equal(f.copies[0].source.texture, from); assert.equal(f.copies[0].destination.texture, to);
  assert.deepEqual(f.copies[0].source.origin, [1, 0, 0]);
  assert.deepEqual(f.copies[0].destination.origin, [0, 1, 0]);
  await f.renderer.waitForGPU();
  const cancelled = new Promise(resolve => { resume = resolve; });
  f.renderer._enqueue({transfer: true, awaitSubmission: true, issue: () => cancelled, resolve() {}, reject: assert.fail});
  f.renderer.copyTextureToTexture(source, destination);
  destination.dispose(); resume();
  while (f.renderer._drain) await f.renderer._drain;
  assert.equal(f.copies.length, 1);
  await assert.rejects(f.renderer.waitForGPU(), {code: 'THREE_COMPUTE_TEXTURE_STALE'});
  assert.equal(from.destroyed + to.destroyed, 0);
});

test('external destination mip generation uses only the caller-provided render attachment capability', async t => {
  const f = fixture(t), noRender = copyTexture(image({usage: 6})); noRender.generateMipmaps = true;
  assert.throws(() => f.inputs.captureCopyDestination(noRender), /Generated sampled mips/);
  const native = image({usage: 2 | 4 | 16}), texture = copyTexture(native); texture.generateMipmaps = true;
  const destination = f.inputs.captureCopyDestination(texture);
  assert.throws(() => f.inputs.copyShape(destination), /COPY_SRC/);
  assert.equal(f.inputs.copyShape(destination, {destination: true}).mipLevelCount, 3);
  let written;
  f.inputs.writeCopyDestination(destination, image => { written = image; });
  assert.equal(written, native); assert.equal(f.device.mipPasses.length, 2);
  assert.equal(f.device.textures.length, 0); assert.equal(f.device.textureWrites.length, 0);
  f.inputs.release(destination); texture.dispose(); noRender.dispose();
  await f.inputs.whenIdle(); assert.equal(native.destroyed, 0);
});

test('public native renderer shares an external mip image between material drawing, initTexture and TSL compute', async t => {
  const f = rendererFixture(t), native = image(), texture = new T.ExternalTexture(native), N = T.TSL;
  const material = new T.MeshBasicNodeMaterial(); material.colorNode = N.texture(texture).level(1);
  const object = new T.Mesh(new T.PlaneGeometry(), material), scene = new T.Scene(); scene.add(object);
  const camera = new T.PerspectiveCamera(50, 1, .1, 20); camera.position.z = 4;
  const output = new T.StorageBufferAttribute(1, 4), values = N.storage(output, 'vec4', 1);
  const kernel = N.Fn(() => { values.element(0).assign(N.textureLoad(texture, N.ivec2(0), 1)); })().compute(1);
  t.after(() => { kernel.dispose(); texture.dispose(); object.geometry.dispose(); material.dispose(); });
  await f.renderer.init(); f.renderer.initTexture(texture);
  await f.renderer.renderAsync(scene, camera); await f.renderer.computeAsync(kernel); await f.renderer.waitForGPU();
  const draws = f.device.snapshots.flat().filter(draw => draw.pipeline.vertex.entryPoint === 'main');
  assert.equal(draws.length, 1); assert.equal(f.computes.length, 1);
  const resources = groups => [...groups.values()].flatMap(value => (value.group ?? value).entries.map(entry => entry.resource));
  const drawn = resources(draws[0].groups).find(resource => resource?.texture === native);
  const computed = resources(f.computes[0].groups).find(resource => resource?.texture === native);
  assert.ok(drawn); assert.equal(computed, drawn);
  assert.match(draws[0].pipeline.fragment.module.code, /textureSampleLevel/);
  assert.match(f.computes[0].pipeline.compute.module.code, /textureLoad/);
  assert.ok(!f.textures.includes(native)); assert.equal(f.renderer._getSampledTextureInputs().diagnostics.snapshotBytes, 0);
  const source = new T.WGSLNodeBuilder(object, f.renderer); source.scene = scene; source.camera = camera; source.build();
  const canonical = code => code.replace(/nodeUniform\d+/g, 'nodeUniform');
  assert.equal(canonical(draws[0].pipeline.fragment.module.code), canonical(source.fragmentShader));
  f.renderer.dispose(); assert.equal(native.destroyed, 0);
});
