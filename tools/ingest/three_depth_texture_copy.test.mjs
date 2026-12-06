/** Real renderer/source owners and recorded GPU commands. These checks prove
 * depth-copy routing, binding identity and lifetime, not executed GPU pixels. */
import test from 'node:test';
import assert from 'node:assert/strict';
import * as T from '../../upstream/three.js/build/three.webgpu.js';
import Textures from '../../upstream/three.js/src/renderers/common/Textures.js';
import {createWebGPURendererClass} from './three_renderer.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';

const TYPES = {depth16unorm: T.UnsignedShortType, depth24plus: T.UnsignedIntType,
  depth32float: T.FloatType, 'depth24plus-stencil8': T.UnsignedInt248Type, 'depth32float-stencil8': T.FloatType};
function image(options = {}) {
  return {width: 4, height: 3, depthOrArrayLayers: 1, mipLevelCount: 1, sampleCount: 1,
    dimension: '2d', format: 'depth32float', usage: 7, destroyed: 0, ...options,
    createView(descriptor = {}) { return {texture: this, ...descriptor}; }, destroy() { this.destroyed++; }};
}
function external(native) {
  return Object.assign(new T.ExternalTexture(native), {isDepthTexture: true,
    type: TYPES[native.format], format: T.DepthFormat, compareFunction: null,
    minFilter: T.NearestFilter, magFilter: T.NearestFilter, generateMipmaps: false,
    flipY: false, image: {width: native.width, height: native.height}});
}
function endpoint(t, kind, format = 'depth32float', options = {}) {
  if (kind === 'external') {
    const native = image({format, ...options}), texture = external(native);
    t.after(() => texture.dispose()); return {texture, native};
  }
  const texture = new T.DepthTexture(options.width ?? 4, options.height ?? 3, TYPES[format],
    undefined, undefined, undefined, T.NearestFilter, T.NearestFilter, 1,
    format.endsWith('-stencil8') ? T.DepthStencilFormat : T.DepthFormat);
  t.after(() => texture.dispose());
  if (kind === 'detached') return {texture};
  const target = new T.RenderTarget(options.width ?? 4, options.height ?? 3,
    {depthTexture: texture, stencilBuffer: format.endsWith('-stencil8'), ...options});
  t.after(() => target.dispose()); return {texture, target};
}
function fixture(t) {
  const device = geometryDevice(), textures = [], copies = [], computes = [];
  device.features = new Set(['float32-filterable', 'depth32float-stencil8']);
  Object.assign(device.limits, {maxTextureDimension2D: 8192, maxTextureArrayLayers: 256, maxBindingsPerBindGroup: 1000});
  device.createTexture = descriptor => {
    const native = image({...descriptor, width: descriptor.size.width ?? descriptor.size[0],
      height: descriptor.size.height ?? descriptor.size[1],
      depthOrArrayLayers: descriptor.size.depthOrArrayLayers ?? descriptor.size[2] ?? 1});
    textures.push(native); return native;
  };
  device.createSampler = descriptor => ({...descriptor});
  device.queue.writeTexture = () => assert.fail('depth copies must not upload CPU pixels');
  device.createComputePipeline = descriptor => ({...descriptor, getBindGroupLayout: () => ({})});
  device.createComputePipelineAsync = async descriptor => device.createComputePipeline(descriptor);
  const encode = device.createCommandEncoder;
  device.createCommandEncoder = () => {
    const encoder = encode(), passes = [];
    return {...encoder, copyTextureToTexture(source, destination, size) {
      copies.push({source: {...source, origin: Array.isArray(source.origin) ? [...source.origin] : {...source.origin}},
        destination: {...destination, origin: Array.isArray(destination.origin) ? [...destination.origin] : {...destination.origin}},
        size: Array.isArray(size) ? [...size] : [size.width, size.height, size.depthOrArrayLayers]});
    }, beginComputePass() {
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
  t.after(() => renderer.dispose()); return {renderer, device, textures, copies, computes};
}
const box = (width = 4, height = 3) => new T.Box2(new T.Vector2(), new T.Vector2(width, height));
const resources = groups => [...groups.values()].flatMap(value => (value.group ?? value).entries.map(entry => entry.resource));

test('pinned source copies external depth as a raw full-surface command with all native aspects', t => {
  const f = fixture(t), backend = new T.WebGPUBackend(); backend.device = f.device;
  const owner = new Textures({}, backend, {createTexture() {}, destroyTexture() {}});
  for (const format of ['depth16unorm', 'depth24plus', 'depth32float']) {
    const source = endpoint(t, 'external', format), destination = endpoint(t, 'external', format);
    owner.updateTexture(source.texture); owner.updateTexture(destination.texture);
    backend.copyTextureToTexture(source.texture, destination.texture);
    const copy = f.copies.at(-1);
    assert.equal(copy.source.texture, source.native); assert.equal(copy.destination.texture, destination.native);
    assert.equal(copy.source.aspect, 'all'); assert.equal(copy.destination.aspect, 'all');
    assert.deepEqual(copy.size, [4, 3, 1]);
  }
  assert.equal(f.copies.length, 3); assert.equal(f.textures.length, 0);
});

for (const from of ['external', 'detached', 'target']) for (const to of ['external', 'detached', 'target'])
test(`native depth ${from} -> ${to} copies share the existing sampled allocation`, async t => {
  const f = fixture(t), source = endpoint(t, from), destination = endpoint(t, to);
  await f.renderer.init();
  assert.equal(f.renderer.copyTextureToTexture(source.texture, destination.texture), undefined);
  await f.renderer.waitForGPU(); assert.equal(f.copies.length, 1);
  const copy = f.copies[0];
  assert.equal(copy.source.texture.format, 'depth32float'); assert.equal(copy.destination.texture.format, 'depth32float');
  assert.equal(copy.source.aspect, 'all'); assert.equal(copy.destination.aspect, 'all');
  assert.deepEqual(copy.size, [4, 3, 1]); assert.equal(copy.source.mipLevel, 0); assert.equal(copy.destination.mipLevel, 0);
  if (source.native) assert.equal(copy.source.texture, source.native);
  if (destination.native) assert.equal(copy.destination.texture, destination.native);
  assert.equal(copy.destination.texture.usage & 2, 2);
  const inputs = f.renderer._getSampledTextureInputs();
  const read = inputs.captureBinding({texture: destination.texture, isSampledTexture: true});
  inputs.withDispatch([read], () => assert.equal(inputs.resolve(read).texture, copy.destination.texture));
  inputs.release(read); assert.equal(f.device.passes.length, 0); assert.equal(f.computes.length, 0);
  f.renderer.dispose();
  if (source.native) assert.equal(source.native.destroyed, 0);
  if (destination.native) assert.equal(destination.native.destroyed, 0);
});

for (const format of ['depth24plus-stencil8', 'depth32float-stencil8'])
test(`${format} owned copies preserve both native aspects without a depth-only shader`, async t => {
  const f = fixture(t), source = endpoint(t, 'detached', format), destination = endpoint(t, 'target', format);
  await f.renderer.init(); f.renderer.copyTextureToTexture(source.texture, destination.texture);
  f.renderer.copyTextureToTexture(destination.texture, source.texture); await f.renderer.waitForGPU();
  assert.equal(f.copies.length, 2); assert.equal(f.device.passes.length, 0);
  for (const copy of f.copies) {
    assert.equal(copy.source.texture.format, format); assert.equal(copy.destination.texture.format, format);
    assert.equal(copy.source.aspect, 'all'); assert.equal(copy.destination.aspect, 'all');
  }
  assert.equal(f.copies[0].destination.texture, f.copies[1].source.texture);
  assert.equal(f.copies[0].source.texture, f.copies[1].destination.texture);
});

test('native depth copies reject partial regions, different formats, mips, multisampling and missing native permissions', async t => {
  const f = fixture(t), source = endpoint(t, 'external'), destination = endpoint(t, 'detached');
  await f.renderer.init(); const before = f.textures.length;
  assert.throws(() => f.renderer.copyTextureToTexture(source.texture, destination.texture, box(2, 3)), /complete source and destination/);
  assert.throws(() => f.renderer.copyTextureToTexture(source.texture, destination.texture, box(3, 3), new T.Vector2(1, 0)), /complete source and destination/);
  assert.throws(() => f.renderer.copyTextureToTexture(source.texture, endpoint(t, 'detached', 'depth24plus').texture), /copy-compatible/);
  assert.throws(() => f.renderer.copyTextureToTexture(source.texture, destination.texture, null, null, 1), /mip level zero/);
  assert.throws(() => f.renderer.copyTextureToTexture(source.texture, endpoint(t, 'target', 'depth32float', {samples: 4}).texture), /single-sample/);
  assert.throws(() => f.renderer.copyTextureToTexture(endpoint(t, 'external', 'depth32float', {usage: 6}).texture, destination.texture), /COPY_SRC/);
  assert.throws(() => f.renderer.copyTextureToTexture(source.texture, endpoint(t, 'external', 'depth32float', {usage: 5}).texture), /COPY_DST/);
  destination.texture.generateMipmaps = true;
  assert.throws(() => f.renderer.copyTextureToTexture(source.texture, destination.texture), /cannot generate color mipmaps/);
  destination.texture.generateMipmaps = false; source.texture.image = null;
  assert.throws(() => f.renderer.copyTextureToTexture(source.texture, destination.texture, box()), TypeError);
  assert.equal(f.copies.length, 0); assert.equal(f.device.submissions.length, 0); assert.equal(f.textures.length, before);
});

test('native depth aliases cannot copy the same physical subresource', async t => {
  const f = fixture(t), native = image(), source = external(native), destination = external(native);
  t.after(() => { source.dispose(); destination.dispose(); }); await f.renderer.init();
  assert.throws(() => f.renderer.copyTextureToTexture(source, source), /same mip subresource/);
  assert.throws(() => f.renderer.copyTextureToTexture(source, destination), /same native subresource/);
  assert.equal(f.copies.length, 0); assert.equal(f.device.submissions.length, 0); assert.equal(native.destroyed, 0);
});

test('native target depth enables raw destinations for single-sample storage without changing MSAA usage', async t => {
  const f = fixture(t), single = endpoint(t, 'target'), multi = endpoint(t, 'target', 'depth32float', {samples: 4});
  await f.renderer.init(); f.renderer.initRenderTarget(single.target); f.renderer.initRenderTarget(multi.target);
  await f.renderer.waitForGPU();
  const depths = f.textures.filter(native => native.format === 'depth32float');
  assert.equal(depths.length, 2);
  assert.equal(depths.find(native => native.sampleCount === 1).usage & 2, 2);
  assert.equal(depths.find(native => native.sampleCount === 4).usage & 2, 0);
});

test('queued depth copies retain accepted native generations and captured regions', async t => {
  const f = fixture(t), source = endpoint(t, 'external'), destination = endpoint(t, 'external');
  await f.renderer.init(); let resume;
  const blocked = new Promise(resolve => { resume = resolve; }); t.after(() => resume());
  f.renderer._enqueue({transfer: true, awaitSubmission: true, issue: () => blocked, resolve() {}, reject: assert.fail});
  const region = box(), position = new T.Vector2();
  f.renderer.copyTextureToTexture(source.texture, destination.texture, region, position);
  const nextSource = image(), nextDestination = image();
  source.texture.sourceTexture = nextSource; source.texture.needsUpdate = true;
  destination.texture.sourceTexture = nextDestination; destination.texture.needsUpdate = true;
  f.renderer.copyTextureToTexture(source.texture, destination.texture, region, position);
  region.max.x = 1; position.x = 1; assert.equal(f.copies.length, 0); resume();
  while (f.renderer._drain) await f.renderer._drain;
  await f.renderer.waitForGPU(); assert.equal(f.copies.length, 2);
  assert.equal(f.copies[0].source.texture, source.native); assert.equal(f.copies[0].destination.texture, destination.native);
  assert.equal(f.copies[1].source.texture, nextSource); assert.equal(f.copies[1].destination.texture, nextDestination);
  for (const copy of f.copies) { assert.deepEqual(copy.size, [4, 3, 1]); assert.deepEqual(copy.destination.origin, [0, 0, 0]); }
  f.renderer.dispose(); assert.equal(source.native.destroyed + destination.native.destroyed + nextSource.destroyed + nextDestination.destroyed, 0);
});

for (const kind of ['external', 'detached', 'target'])
test(`disposing a queued ${kind} depth endpoint cancels its copy before GPU submission`, async t => {
  const f = fixture(t), source = endpoint(t, kind), destination = endpoint(t, 'external');
  await f.renderer.init(); let resume;
  const blocked = new Promise(resolve => { resume = resolve; }); t.after(() => resume());
  f.renderer._enqueue({transfer: true, awaitSubmission: true, issue: () => blocked, resolve() {}, reject: assert.fail});
  f.renderer.copyTextureToTexture(source.texture, destination.texture);
  source.target ? source.target.setSize(8, 6) : source.texture.dispose(); resume();
  while (f.renderer._drain) await f.renderer._drain;
  await assert.rejects(f.renderer.waitForGPU(), /STALE|disposed|resized|generation/i);
  assert.equal(f.copies.length, 0); assert.equal(destination.native.destroyed, 0);
});

test('copied depth is the same native image subsequently read by graphics and compute', async t => {
  const f = fixture(t), source = endpoint(t, 'external'), destination = endpoint(t, 'detached'), N = T.TSL;
  await f.renderer.init(); f.renderer.copyTextureToTexture(source.texture, destination.texture);
  const copied = f.copies[0].destination.texture;
  const material = new T.MeshBasicNodeMaterial(); material.colorNode = N.vec3(N.textureLoad(destination.texture, N.ivec2(0)));
  const object = new T.Mesh(new T.PlaneGeometry(), material), scene = new T.Scene(); scene.add(object);
  const camera = new T.PerspectiveCamera(50, 1, .1, 20); camera.position.z = 4;
  const values = N.storage(new T.StorageBufferAttribute(1, 1), 'float', 1);
  const kernel = N.Fn(() => { values.element(0).assign(N.textureLoad(destination.texture, N.ivec2(0))); })().compute(1);
  t.after(() => { kernel.dispose(); material.dispose(); object.geometry.dispose(); });
  await f.renderer.renderAsync(scene, camera); await f.renderer.computeAsync(kernel); await f.renderer.waitForGPU();
  const draw = f.device.snapshots.flat().find(draw => draw.pipeline.vertex.entryPoint === 'main');
  assert.ok(resources(draw.groups).some(resource => resource?.texture === copied));
  assert.ok(resources(f.computes[0].groups).some(resource => resource?.texture === copied));
  assert.match(draw.pipeline.fragment.module.code, /texture_depth_2d/);
  assert.match(f.computes[0].pipeline.compute.module.code, /textureLoad\(/);
});

test('native depth-copy validation failures remain visible through renderer completion', async t => {
  const f = fixture(t), source = endpoint(t, 'external'), destination = endpoint(t, 'detached');
  await f.renderer.init(); f.device.scopeError = {message: 'invalid native depth copy'};
  f.renderer.copyTextureToTexture(source.texture, destination.texture);
  await assert.rejects(f.renderer.waitForGPU(), /invalid native depth copy/);
  assert.equal(source.native.destroyed, 0); assert.equal(f.device.scopes.length, 0);
});
