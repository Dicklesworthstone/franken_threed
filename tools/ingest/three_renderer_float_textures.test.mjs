import test from 'node:test';
import assert from 'node:assert/strict';
import * as N from '../../upstream/three.js/src/Three.WebGPU.js';
import {createWebGPURendererClass} from './three_renderer.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';

const drain = async renderer => { while (renderer._drain) await renderer._drain; };
const extent = size => Array.isArray(size) ? size : [size.width, size.height ?? 1, size.depthOrArrayLayers ?? 1];
const channels = new Map([[N.RedFormat, 1], [N.RGFormat, 2], [N.RGBAFormat, 4]]);

async function fixture(t, dimension, filterable = false, format = N.RGBAFormat) {
  // The pinned builder caches feature support at module scope. Separate original
  // module instances keep the two device capabilities independent in this test.
  const {default: SourceBuilder} = await import(new URL(
    `../../upstream/three.js/src/renderers/webgpu/nodes/WGSLNodeBuilder.js?float-textures=${filterable}`, import.meta.url));
  const T = {...N, WGSLNodeBuilder: SourceBuilder}, device = geometryDevice(), uploads = [];
  device.features = new Set(filterable ? ['float32-filterable'] : []);
  Object.assign(device.limits, {maxTextureDimension2D: 8192, maxTextureDimension3D: 128,
    maxTextureArrayLayers: 256, maxBindingsPerBindGroup: 1000});
  device.createTexture = descriptor => {
    const [width, height, depthOrArrayLayers = 1] = extent(descriptor.size);
    return {dimension: '2d', sampleCount: 1, ...descriptor, width, height, depthOrArrayLayers,
      createView(options = {}) { return {texture: this, ...options}; }, destroy() { this.destroyed = true; }};
  };
  device.createSampler = descriptor => ({...descriptor});
  device.queue.writeTexture = (destination, data, layout, size) => uploads.push({destination, layout: {...layout},
    size: extent(size), bytes: new Uint8Array(data.buffer ?? data, data.byteOffset ?? 0, data.byteLength).slice()});
  device.createRenderPipeline = descriptor => ({...descriptor, getBindGroupLayout: index => ({index})});
  let configured;
  const canvas = {width: 32, height: 24, style: {}, getContext: () => ({configure(value) { configured = value; },
    unconfigure() {}, getCurrentTexture: () => device.createTexture({size: [32, 24], format: configured.format,
      usage: configured.usage})})};
  const Renderer = createWebGPURendererClass(T, {maxDraws: 8, maxBindings: 16}), renderer = new Renderer({canvas, device});
  renderer.outputColorSpace = N.LinearSRGBColorSpace;
  const count = channels.get(format), data = Float32Array.from({length: 4 * (dimension === 3 ? 2 : 1) * count},
    (_, index) => (index - 4) / 8);
  const texture = dimension === 3 ? new N.Data3DTexture(data, 2, 2, 2) : new N.DataTexture(data, 2, 2, format, N.FloatType);
  Object.assign(texture, {format, type: N.FloatType, minFilter: N.LinearFilter, magFilter: N.LinearFilter,
    generateMipmaps: false});
  texture.needsUpdate = true;
  const sample = dimension === 3 ? N.TSL.texture3D(texture, N.TSL.vec3(.25, .5, .75))
    : N.TSL.texture(texture, N.TSL.vec2(.25, .75));
  const material = new N.MeshBasicNodeMaterial(); material.fragmentNode = sample;
  const scene = new N.Scene(), camera = new N.PerspectiveCamera(50, 1, .1, 30); camera.position.z = 4;
  const geometry = new N.PlaneGeometry(), object = new N.Mesh(geometry, material);
  object.frustumCulled = false; scene.add(object);
  t.after(() => { renderer.dispose(); material.dispose(); geometry.dispose(); texture.dispose(); });
  await renderer.init();
  return {SourceBuilder, renderer, device, uploads, texture, data, sample, material, scene, camera, object, count};
}

function sourceShader(f) {
  const builder = new f.SourceBuilder(f.object, f.renderer);
  builder.material = f.material; builder.context.material = f.material;
  builder.scene = f.scene; builder.camera = f.camera;
  builder.clippingContext = {unionPlanes: [], intersectionPlanes: []};
  builder.build();
  return builder.fragmentShader;
}
function draws(f) { return f.device.snapshots.flat().filter(draw => draw.streams.size); }
function layouts(draw) { return [...draw.groups.values()].flatMap(({group}) => group.layout.entries); }
function pixels(upload, count) {
  const [width, height, depth = 1] = upload.size, values = [];
  const rowBytes = upload.layout.bytesPerRow ?? width * count * 4;
  const rows = upload.layout.rowsPerImage ?? height;
  for (let z = 0; z < depth; z++) for (let y = 0; y < height; y++) {
    const offset = (upload.layout.offset ?? 0) + (z * rows + y) * rowBytes;
    values.push(...new Float32Array(upload.bytes.buffer, offset, width * count));
  }
  return values;
}
function sourceUploads(f) { return f.uploads.filter(upload => upload.destination.texture.width === 2 &&
  upload.destination.texture.height === 2 && upload.destination.texture.format.endsWith('32float')); }

async function renderAndCheck(f, filterable) {
  const expected = sourceShader(f);
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  const draw = draws(f).at(-1); assert.ok(draw, 'native owner submits the source graph');
  assert.equal(draw.pipeline.fragment.module.code, expected, 'preserve the pinned source WGSL exactly');
  assert.match(expected, filterable ? /textureSample\s*\(/ : /textureLoad\s*\(/);
  const entries = layouts(draw), sampled = entries.filter(entry => entry.texture);
  assert.equal(sampled.length, 1);
  assert.equal(sampled[0].texture.sampleType, filterable ? 'float' : 'unfilterable-float');
  assert.equal(sampled[0].texture.viewDimension, f.texture.isData3DTexture ? '3d' : '2d');
  assert.equal(entries.filter(entry => entry.sampler).length, filterable ? 1 : 0,
    'a source texel load must not acquire a filtering sampler');
  if (filterable) assert.equal(entries.find(entry => entry.sampler).sampler.type, 'filtering');
  assert.deepEqual(pixels(sourceUploads(f).at(-1), f.count), [...f.data], 'upload float32 values without conversion');
}

test('native float32 2D and volume graphs keep source load fallback without filterable feature', async t => {
  for (const dimension of [2, 3]) for (const format of [N.RedFormat, N.RGFormat, N.RGBAFormat])
    await renderAndCheck(await fixture(t, dimension, false, format), false);
});

test('native float32 filtering keeps the source sampler path when the device enables it', async t => {
  for (const dimension of [2, 3]) await renderAndCheck(await fixture(t, dimension, true), true);
});

test('native float32 explicit levels admit source 2D filtering and reject unsupported 3D filtering', async t => {
  const f = await fixture(t, 2); f.material.fragmentNode = f.sample.level(0);
  const expected = sourceShader(f); assert.match(expected, /tsl_biquadraticTexture\s*\(/);
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.equal(draws(f).at(-1).pipeline.fragment.module.code, expected);
  assert.equal(layouts(draws(f).at(-1)).filter(entry => entry.sampler).length, 0);
  const volume = await fixture(t, 3); volume.material.fragmentNode = volume.sample.level(0);
  await assert.rejects(volume.renderer.compileAsync(volume.scene, volume.camera), /filtered 3D|3D.*level|volume.*level/i);
  assert.equal(draws(volume).length, 0);
});

test('2D wrap edits keep application uniform accessors at NodeFrame frequency', async t => {
  const f = await fixture(t, 2, true), reads = [], gains = [];
  const scale = N.TSL.uniform(1).onObjectUpdate(() => {
    const gain = reads.length % 4 ? .5 : 1;
    gains.push(gain);
    return gain;
  });
  f.material.fragmentNode = f.sample.mul(scale);
  const shader = sourceShader(f);
  f.renderer.render(f.scene, f.camera);
  for (const key of ['getUpdateType', 'updateReference']) {
    const method = scale[key];
    Object.defineProperty(scale, key, {get() { reads.push(key); return method; }});
  }
  f.texture.wrapS = N.RepeatWrapping; f.data.fill(.25);
  f.renderer.render(f.scene, f.camera);
  f.texture.needsUpdate = true;
  f.renderer.render(f.scene, f.camera);
  f.texture.wrapS = N.ClampToEdgeWrapping;
  f.renderer.render(f.scene, f.camera);
  await f.renderer.waitForGPU();
  assert.deepEqual(gains, [1, .5, 1, .5]);
  assert.deepEqual(reads, Array(3).fill(['getUpdateType', 'updateReference']).flat());
  const rendered = draws(f);
  assert.equal(sourceUploads(f).length, 2);
  for (const draw of rendered) assert.equal(draw.pipeline.fragment.module.code, shader);
  assert.deepEqual(rendered.map(draw => [...draw.groups.values()].flatMap(({group}) =>
    group.entries.map(entry => entry.resource.addressModeU)).filter(Boolean)),
    [['clamp-to-edge'], ['clamp-to-edge'], ['repeat'], ['repeat']]);
});

test('compatible map replacements keep the new texture on the retained sampler path', async t => {
  const f = await fixture(t, 2, true), replacement = f.texture.clone(), reads = [];
  t.after(() => replacement.dispose());
  const scale = N.TSL.uniform(1).onObjectUpdate(() => 1);
  f.material.fragmentNode = f.sample.mul(scale);
  f.renderer.render(f.scene, f.camera);
  f.sample.value = replacement; f.renderer.render(f.scene, f.camera);
  for (const key of ['getUpdateType', 'updateReference']) {
    const method = scale[key];
    Object.defineProperty(scale, key, {get() { reads.push(key); return method; }});
  }
  replacement.wrapS = N.RepeatWrapping; replacement.needsUpdate = true;
  f.renderer.render(f.scene, f.camera); await f.renderer.waitForGPU();
  assert.deepEqual(reads, ['getUpdateType', 'updateReference']);
  assert.equal(draws(f).length, 3);
  assert.equal(draws(f)[0].pipeline, draws(f)[2].pipeline);
});

test('exchanging a sampled map separates live sampler selection from the installed bind group', async t => {
  const f = await fixture(t, 2, true), replacement = f.texture.clone(), reads = [];
  t.after(() => replacement.dispose());
  const scale = N.TSL.uniform(1).onObjectUpdate(() => 1);
  f.material.fragmentNode = f.sample.mul(scale);
  const draw = () => f.renderer.render(f.scene, f.camera);
  draw();
  for (const key of ['getUpdateType', 'updateReference']) {
    const method = scale[key];
    Object.defineProperty(scale, key, {get() { reads.push(key); return method; }});
  }
  f.sample.value = replacement; draw();
  replacement.wrapS = N.RepeatWrapping; draw();
  replacement.needsUpdate = true; draw();
  replacement.wrapS = N.MirroredRepeatWrapping; replacement.needsUpdate = true; draw();
  f.texture.wrapS = N.RepeatWrapping; f.sample.value = f.texture; draw();
  await f.renderer.waitForGPU();
  assert.deepEqual(draws(f).map(draw => [...draw.groups.values()].flatMap(({group}) =>
    group.entries.map(entry => entry.resource.addressModeU)).filter(Boolean)),
    [['clamp-to-edge'], ['clamp-to-edge'], ['clamp-to-edge'], ['clamp-to-edge'], ['mirror-repeat'], ['clamp-to-edge']]);
  assert.deepEqual(reads, Array(5).fill(['getUpdateType', 'updateReference']).flat());
});

test('materialColor keeps material.map exchanges at NodeFrame frequency and validates the new image', async t => {
  const f = await fixture(t, 2, true), other = f.texture.clone(), reads = [];
  other.source = new N.TextureSource({data: f.data.slice().fill(.75), width: 2, height: 2});
  t.after(() => other.dispose());
  let updates = 0;
  const scale = N.TSL.uniform(1).onObjectUpdate(() => { updates++; return 1; });
  f.material.map = f.texture;
  f.material.fragmentNode = N.TSL.materialColor.mul(scale);
  const draw = () => f.renderer.render(f.scene, f.camera);
  draw();
  for (const key of ['getUpdateType', 'updateReference']) {
    const method = scale[key];
    Object.defineProperty(scale, key, {get() { reads.push(key); return method; }});
  }
  f.material.map = other; draw();
  f.material.map = f.texture; draw();
  await f.renderer.waitForGPU();
  assert.deepEqual(reads, ['getUpdateType', 'updateReference', 'getUpdateType', 'updateReference']);
  assert.equal(updates, 3);
  const views = draws(f).map(draw => [...draw.groups.values()].flatMap(({group}) =>
    group.entries.map(entry => entry.resource.texture).filter(Boolean))[0]);
  assert.notEqual(views[0], views[1]);
  assert.equal(views[0], views[2]);
  other.image.data = new Float32Array(1); other.needsUpdate = true;
  f.material.map = other;
  assert.throws(draw, /byte|data|storage/i);
  assert.equal(updates, 3);
});

test('two sampled maps can trade equal-version textures without walking update properties again', async t => {
  const f = await fixture(t, 2, true), other = f.texture.clone(), reads = [];
  other.source = new N.TextureSource({data: f.data.slice().fill(.5), width: 2, height: 2});
  t.after(() => other.dispose());
  const right = N.TSL.texture(other, N.TSL.vec2(.5));
  let join = false;
  const gain = N.TSL.uniform(1).onObjectUpdate(() => {
    if (join) right.value = other;
    return 1;
  });
  f.material.fragmentNode = f.sample.mul(right).mul(gain);
  assert.equal(other.version, f.texture.version);
  f.renderer.render(f.scene, f.camera);
  for (const key of ['getUpdateType', 'updateReference']) {
    const method = gain[key];
    Object.defineProperty(gain, key, {get() { reads.push(key); return method; }});
  }
  f.sample.value = other; right.value = f.texture;
  f.renderer.render(f.scene, f.camera);
  await f.renderer.waitForGPU();
  assert.deepEqual(reads, ['getUpdateType', 'updateReference']);
  assert.equal(draws(f)[1].pipeline, draws(f)[0].pipeline);
  // A late join must bind the current view to both slots. On the next
  // compile the new alias partition needs only one binding.
  join = true;
  f.renderer.render(f.scene, f.camera);
  f.renderer.render(f.scene, f.camera);
  await f.renderer.waitForGPU();
  const views = draws(f).map(draw => [...draw.groups.values()].flatMap(({group}) =>
    group.entries.map(entry => entry.resource.texture).filter(Boolean)));
  assert.notEqual(views[0][0], views[0][1]);
  assert.equal(views[1][0], views[0][1]);
  assert.equal(views[1][1], views[0][0]);
  assert.equal(views[2][0], views[2][1]);
  assert.deepEqual(draws(f).map(draw => layouts(draw).filter(entry => entry.texture).length), [2, 2, 2, 1]);
});

test('queued draws select both samplers together when either map requests a new group', async t => {
  const f = await fixture(t, 2, true), replacement = f.texture.clone(), other = f.texture.clone();
  t.after(() => { replacement.dispose(); other.dispose(); });
  f.material.fragmentNode = f.sample.mul(N.TSL.texture(other, N.TSL.vec2(.5)));
  const draw = () => f.renderer.render(f.scene, f.camera);
  draw();
  f.sample.value = replacement; draw();
  replacement.wrapS = N.RepeatWrapping; draw();
  replacement.needsUpdate = true; draw();
  // A companion sampler change installs both current selections, even
  // though the first texture needs no further update.
  other.wrapT = N.MirroredRepeatWrapping; other.needsUpdate = true; draw();
  f.sample.value = f.texture; draw();
  replacement.wrapS = N.MirroredRepeatWrapping;
  f.sample.value = replacement; draw();
  await f.renderer.waitForGPU();
  const modes = draws(f).map(draw => [...draw.groups.values()].flatMap(({group}) =>
    group.entries.map(entry => entry.resource).filter(resource => resource.addressModeU))
    .map((sampler, i) => i ? sampler.addressModeV : sampler.addressModeU));
  const clamp = 'clamp-to-edge', mirror = 'mirror-repeat';
  assert.deepEqual(modes, [[clamp, clamp], [clamp, clamp], [clamp, clamp], [clamp, clamp],
    ['repeat', mirror], [clamp, mirror], ['repeat', mirror]]);
});

test('a second sampled texture participates in the bind group version on return', async t => {
  const f = await fixture(t, 2, true), replacement = f.texture.clone(), other = f.texture.clone();
  t.after(() => { replacement.dispose(); other.dispose(); });
  f.material.fragmentNode = f.sample.mul(N.TSL.texture(other, N.TSL.vec2(.5)));
  f.renderer.render(f.scene, f.camera);
  f.sample.value = replacement;
  f.renderer.render(f.scene, f.camera);
  other.needsUpdate = true;
  f.texture.wrapS = N.RepeatWrapping; f.sample.value = f.texture;
  f.renderer.render(f.scene, f.camera);
  await f.renderer.waitForGPU();
  const group = [...draws(f).at(-1).groups.values()].find(({group}) =>
    group.entries.filter(entry => entry.resource.addressModeU).length === 2);
  assert.deepEqual(group.group.entries.map(entry => entry.resource.addressModeU).filter(Boolean), ['repeat', 'clamp-to-edge']);
});

test('2D sampler reuse validates new uploads before hooks and changes made inside NodeFrame', async t => {
  const f = await fixture(t, 2, true);
  let updates = 0;
  const scale = N.TSL.uniform(1).onObjectUpdate(() => {
    if (++updates === 2) {
      f.texture.wrapT = N.RepeatWrapping; f.data.fill(.75); f.texture.needsUpdate = true;
    }
    return 1;
  });
  f.material.fragmentNode = f.sample.mul(scale);
  f.renderer.render(f.scene, f.camera);
  f.texture.wrapT = N.MirroredRepeatWrapping;
  f.renderer.render(f.scene, f.camera);
  await f.renderer.waitForGPU();
  assert.equal(updates, 2);
  assert.deepEqual(draws(f).map(draw => [...draw.groups.values()].flatMap(({group}) =>
    group.entries.map(entry => entry.resource.addressModeV)).filter(Boolean)), [['clamp-to-edge'], ['repeat']]);
  assert.deepEqual(pixels(sourceUploads(f).at(-1), f.count), Array(f.data.length).fill(.75));
  f.texture.image.data = new Float32Array(1); f.texture.needsUpdate = true;
  assert.throws(() => f.renderer.render(f.scene, f.camera), /byte|data|storage/i);
  assert.equal(updates, 2, 'the invalid image is rejected before the next update');
});

test('filterable volume wrap edits in a NodeFrame update use the current sampler without changing WGSL', async t => {
  const f = await fixture(t, 3, true);
  let updates = 0;
  const scale = N.TSL.uniform(1).onObjectUpdate(() => {
    f.texture.wrapR = ++updates === 1 ? N.RepeatWrapping : N.MirroredRepeatWrapping;
    f.texture.needsUpdate = true;
    return 1;
  });
  f.material.fragmentNode = f.sample.mul(scale);
  const shader = sourceShader(f);
  assert.match(shader, /textureSample\s*\(/);
  f.renderer.render(f.scene, f.camera);
  const reads = [];
  for (const key of ['getUpdateType', 'updateReference']) {
    const method = scale[key];
    Object.defineProperty(scale, key, {get() { reads.push(key); return method; }});
  }
  f.renderer.render(f.scene, f.camera);
  await f.renderer.waitForGPU();
  const rendered = draws(f);
  assert.equal(updates, 2);
  assert.deepEqual(reads, ['getUpdateType', 'updateReference'], 'only NodeFrame should visit the live uniform');
  assert.equal(rendered.length, 2);
  for (const draw of rendered) assert.equal(draw.pipeline.fragment.module.code, shader);
  assert.deepEqual(rendered.map(draw => [...draw.groups.values()].flatMap(({group}) =>
    group.entries.map(entry => entry.resource.addressModeW)).filter(Boolean)), [['repeat'], ['mirror-repeat']]);
});

test('volume loads without a sampler keep wrap coordinates in the generated shader', async t => {
  const f = await fixture(t, 3);
  const clamp = sourceShader(f);
  f.renderer.render(f.scene, f.camera);
  f.texture.wrapS = N.RepeatWrapping;
  const repeat = sourceShader(f);
  assert.match(repeat, /textureLoad\s*\(/);
  assert.notEqual(repeat, clamp);
  f.renderer.render(f.scene, f.camera);
  await f.renderer.waitForGPU();
  assert.deepEqual(draws(f).map(draw => draw.pipeline.fragment.module.code), [clamp, repeat]);
});

test('queued native float32 volumes retain each callback upload after later source edits', async t => {
  const f = await fixture(t, 3);
  await f.renderer.compileAsync(f.scene, f.camera); f.uploads.length = 0;
  let callbacks = 0;
  f.object.onBeforeRender = () => { f.data.fill(++callbacks + .25); f.texture.needsUpdate = true; };
  f.renderer.render(f.scene, f.camera); f.renderer.render(f.scene, f.camera);
  f.data.fill(99); await drain(f.renderer);
  assert.equal(callbacks, 2, 'source callbacks are neither skipped nor replayed');
  assert.equal(draws(f).length, 2);
  assert.deepEqual(sourceUploads(f).map(upload => pixels(upload, f.count)),
    [Array(f.data.length).fill(1.25), Array(f.data.length).fill(2.25)]);
});
