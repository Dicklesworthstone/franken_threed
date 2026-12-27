/** Genuine source HTMLTexture/VideoTexture/VideoFrameTexture with recording host/GPU media.
 * Tests source WGSL, synchronous capture and owned-frame lifetimes. Host doubles
 * do not establish decoder behavior, color precision or browser pixel parity.
 */
import assert from 'node:assert/strict';
import test from 'node:test';
import * as T from '../../upstream/three.js/build/three.webgpu.js';
import SourceSampler from '../../upstream/three.js/src/renderers/common/nodes/NodeSampler.js';
import {createWebGPURendererClass} from './three_renderer.mjs';
import {hasThreeNodeProgram} from './three_node_program.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';

const N = T.TSL, Renderer = createWebGPURendererClass(T);
function platform(t, {frames = true} = {}) {
  const keys = ['HTMLVideoElement', 'VideoFrame', 'HTMLCanvasElement', 'createImageBitmap'];
  const saved = new Map(keys.map(key => [key, Object.getOwnPropertyDescriptor(globalThis, key)]));
  const owned = [];
  class VideoElement {
    constructor(callbacks = true) {
      Object.assign(this, {videoWidth: 4, videoHeight: 2, width: 800, height: 600, readyState: 2, HAVE_CURRENT_DATA: 2,
        pixels: new Uint8Array(32).fill(17), requests: 0, cancellations: 0, currentTime: 0, paused: true, playbackRate: 1});
      if (callbacks) this.requestVideoFrameCallback = callback => { this.callback = callback; return ++this.requests; };
    }
    frame(value) { this.pixels.fill(value); this.currentTime++; this.callback?.(0, {}); }
    cancelVideoFrameCallback() { this.cancellations++; this.callback = null; }
    play() { assert.fail('Renderer must not start playback'); }
    pause() { assert.fail('Renderer must not alter playback'); }
  }
  class VideoFrame {
    constructor(source, init = {}) {
      if (source instanceof VideoElement && source.readyState < 2 || source.closed)
        throw new DOMException('No current frame', 'InvalidStateError');
      if (source.tainted) throw new DOMException('Cross-origin video', 'SecurityError');
      this.pixels = source instanceof Uint8Array ? source.slice() : source.pixels.slice();
      this.width = init.codedWidth ?? source.width; this.height = init.codedHeight ?? source.height;
      if (source instanceof VideoElement) { this.width = source.frameWidth ?? source.videoWidth; this.height = source.videoHeight; }
      this.closeCalls = 0; this.closed = false; owned.push(this);
    }
    get displayWidth() { return this.closed ? 0 : this.width; }
    get displayHeight() { return this.closed ? 0 : this.height; }
    clone() { return new VideoFrame(this); }
    close() { this.closeCalls++; this.closed = true; }
  }
  class Canvas {
    width = 4; height = 2; pixels = new Uint8Array(32).fill(17);
  }
  Object.assign(globalThis, {HTMLVideoElement: VideoElement, VideoFrame: frames ? VideoFrame : undefined,
    HTMLCanvasElement: Canvas,
    createImageBitmap() { assert.fail('Direct copies must not pass through bitmap color conversion'); }});
  t.after(() => { for (const [key, descriptor] of saved) {
    if (descriptor) Object.defineProperty(globalThis, key, descriptor); else delete globalThis[key];
  }});
  return {VideoElement, VideoFrame, Canvas, owned};
}
function fixture(t, hostOptions = {}, Material = T.MeshBasicNodeMaterial) {
  const host = platform(t, hostOptions), device = geometryDevice(), copies = [], textures = [], captures = [];
  device.features = new Set();
  Object.assign(device.limits, {maxTextureDimension2D: 8192, maxTextureArrayLayers: 256, maxBindingsPerBindGroup: 1000});
  device.createTexture = desc => {
    const value = {dimension: '2d', sampleCount: 1, ...desc,
      width: desc.size.width ?? desc.size[0], height: desc.size.height ?? desc.size[1],
      depthOrArrayLayers: desc.size.depthOrArrayLayers ?? desc.size[2] ?? 1,
      createView(options = {}) { return {texture: this, ...options}; }, destroy() { this.destroyed = true; }};
    textures.push(value); return value;
  };
  device.createSampler = desc => ({...desc}); device.queue.writeTexture = () => {};
  device.queue.copyExternalImageToTexture = (source, destination, size) => {
    if (source.source.tainted) throw new DOMException('Cross-origin video', 'SecurityError');
    assert.notEqual(source.source.closed, true);
    const pixels = source.source.pixels.slice(); destination.texture.pixels = pixels;
    copies.push({source: {...source}, destination: {...destination}, size: [...size], pixels});
  };
  let configuration;
  const canvas = {width: 32, height: 32, style: {}, getContext: () => ({
    configure(value) { configuration = value; }, unconfigure() {},
    getCurrentTexture() { return device.createTexture({size: [32, 32], format: configuration.format, usage: 16}); },
  })};
  const renderer = new Renderer({canvas, device}); renderer.outputColorSpace = T.LinearSRGBColorSpace;
  const material = new Material(), object = new T.Mesh(new T.PlaneGeometry(), material);
  object.frustumCulled = false;
  const scene = new T.Scene(); scene.add(object);
  const camera = new T.PerspectiveCamera(50, 1, .1, 20); camera.position.z = 4;
  const capture = renderer._captureNodeFrame;
  renderer._captureNodeFrame = function(request) { const frame = capture.call(this, request); if (frame) captures.push(frame); return frame; };
  t.after(() => { renderer.dispose(); material.dispose(); object.geometry.dispose(); });
  return {host, device, renderer, material, object, scene, camera, copies, textures, captures};
}
function video(t, f, {callbacks = true, requested = true} = {}) {
  const image = new f.host.VideoElement(callbacks), texture = new T.VideoTexture(image); texture.colorSpace = T.SRGBColorSpace;
  if (requested) texture.needsUpdate = true;
  t.after(() => texture.dispose()); return texture;
}
function frameTexture(t, f, value = 17) {
  const frame = new f.host.VideoFrame(new Uint8Array(32).fill(value), {codedWidth: 4, codedHeight: 2, timestamp: 0});
  const texture = new T.VideoFrameTexture(); texture.colorSpace = T.SRGBColorSpace; texture.setFrame(frame);
  t.after(() => texture.dispose()); return {texture, frame};
}
const draws = f => f.device.snapshots.flat().filter(draw => draw.pipeline.vertex.entryPoint === 'main');
const entries = draw => [...draw.groups.values()].flatMap(({group}) => group.entries);
const view = draw => entries(draw).find(entry => entry.resource?.texture).resource;
const uploaded = (f, texture) => f.copies.find(copy => copy.destination.texture === texture);
const sample = (f, texture) => { f.material.colorNode = N.texture(texture).rgb; };

for (const legacy of [false, true]) test(`HTMLTexture keeps the live element and paint records with the ${legacy ? 'legacy' : 'dictionary'} copy API`, async t => {
  const f = fixture(t, {}, T.MeshBasicMaterial), copies = [], canvas = f.renderer.domElement;
  const a = {parentNode: null, offsetWidth: 12, offsetHeight: 6}, b = {parentNode: null, offsetWidth: 5, offsetHeight: 2};
  const map = new T.HTMLTexture(a), other = new T.HTMLTexture(b); map.flipY = other.flipY = false;
  let paints = 0, layouts = 0, updates = 0, engineMarks = 0;
  Object.assign(canvas, {
    hasAttribute(name) { return name === 'layoutsubtree' && layouts !== 0; },
    setAttribute(name, value) {
      if (name === 'data-engine') {
        assert.equal(value, `three.js r${T.REVISION} webgpu`);
        engineMarks++;
      } else {
        assert.deepEqual([name, value], ['layoutsubtree', 'true']);
        layouts++;
      }
    },
    appendChild(image) { image.parentNode = this; },
    requestPaint() { paints++; },
  });
  f.device.queue.copyElementImageToTexture = legacy
    ? (source, width, height, destination) => copies.push({source, width, height, destination})
    : ({source}, {destination, width, height}) => copies.push({source, width, height, destination});
  map.onUpdate = () => updates++; f.material.map = map;
  await f.renderer.init();
  f.renderer.initTexture(other); f.renderer.render(f.scene, f.camera);
  assert.equal(engineMarks, 1, 'first context acquisition marks the canvas independently of HTML layout');
  assert.equal(a.parentNode, canvas); assert.equal(b.parentNode, canvas); assert.equal(layouts, 1);
  assert.equal(paints, 2); assert.equal(copies.length, 0); assert.equal(updates, 1);
  canvas.onpaint({changedElements: [a]});
  assert.equal(map.version, 2); assert.equal(other.version, 1);
  f.renderer.render(f.scene, f.camera); f.renderer.render(f.scene, f.camera);
  assert.equal(copies.length, 1); assert.equal(copies[0].source, a);
  assert.deepEqual([copies[0].width, copies[0].height], [12, 6]);
  a.offsetWidth = 24; canvas.onpaint(); f.renderer.render(f.scene, f.camera);
  assert.equal(other.version, 2); assert.equal(updates, 3);
  assert.equal(copies[1].width, 12, 'source keeps the allocated extent until disposal');
  const seeds = [], encode = f.device.createCommandEncoder;
  f.device.createCommandEncoder = () => ({...encode(), copyTextureToTexture(from, to) { seeds.push([from.texture, to.texture]); }});
  f.device.createRenderPipeline = d => ({...d, getBindGroupLayout: () => ({})});
  map.source.dataReady = false; map.needsUpdate = true; f.renderer.render(f.scene, f.camera);
  assert.equal(copies.length, 2);
  a.offsetWidth = 9; map.source.dataReady = true; map.flipY = true; canvas.onpaint();
  f.renderer.render(f.scene, f.camera);
  assert.equal(paints, 2, 'resuming uploads does not require a new first paint');
  assert.equal(copies.length, 3); assert.equal(updates, 5);
  map.dispose(); other.dispose(); await f.renderer.waitForGPU();
  assert.equal(canvas.onpaint, null); assert.equal(a.parentNode, canvas); assert.equal(map.image, a);
  const views = draws(f).map(draw => view(draw).texture);
  assert.equal(views.length, 6); assert.notEqual(views[0], views[1]); assert.equal(views[1], views[2]);
  assert.equal(views[1], copies[0].destination.texture); assert.equal(views[3], copies[1].destination.texture);
  assert.notEqual(views[1], views[3]);
  const scratch = copies[2].destination.texture;
  assert.equal(seeds[0][0], views[3]); assert.equal(seeds[0][1], views[4]);
  assert.equal(seeds[1][0], views[4]); assert.equal(seeds[1][1], scratch);
  assert.ok(scratch.destroyed); assert.notEqual(scratch, views[5]);
});

function assertSource(f, descriptor) {
  const source = new T.WGSLNodeBuilder(f.object, f.renderer); source.scene = f.scene; source.camera = f.camera; source.build();
  const canonical = shader => shader.replace(/NodeBuffer_\d+/g, 'NodeBuffer');
  assert.equal(canonical(descriptor.vertex), canonical(source.vertexShader));
  assert.equal(canonical(descriptor.fragment), canonical(source.fragmentShader));
}

for (const kind of ['video', 'frame']) test(`native ${kind} compiles without media capture and preserves source 2D WGSL and upload metadata`, async t => {
  const f = fixture(t), texture = kind === 'video' ? video(t, f) : frameTexture(t, f).texture;
  texture.premultiplyAlpha = true; texture.wrapS = T.RepeatWrapping; sample(f, texture);
  const before = f.host.owned.length, version = texture.version, image = texture.image;
  await f.renderer.compileAsync(f.scene, f.camera);
  assert.equal(f.host.owned.length, before); assert.equal(f.copies.length, 0); assert.equal(texture.version, version);
  await f.renderer.renderAsync(f.scene, f.camera);
  const draw = draws(f)[0], descriptor = f.captures.find(frame => frame.draws.length).draws[0].binding.nodeProgram;
  assertSource(f, descriptor); assert.match(descriptor.fragment, /texture_2d<f32>/); assert.doesNotMatch(descriptor.fragment, /texture_external/);
  assert.equal(view(draw).format, 'rgba8unorm-srgb'); assert.equal(view(draw).texture.width, 4); assert.equal(view(draw).texture.height, 2);
  const copy = uploaded(f, view(draw).texture); assert.notEqual(copy.source.source, image); assert.ok(copy.pixels.every(v => v === 17));
  assert.equal(copy.source.flipY, true); assert.equal(copy.destination.premultipliedAlpha, true); assert.equal(copy.destination.colorSpace, 'srgb');
  assert.equal(texture.image, image); assert.equal(texture.version, version); assert.equal(texture.isVideoTexture, true);
});

for (const kind of ['video', 'frame']) test(`ordinary ${kind === 'video' ? 'MeshBasicMaterial video map' : 'MeshStandardMaterial frame alphaMap'} selects native immutable media without authored nodes`, async t => {
  const f = fixture(t, {}, kind === 'video' ? T.MeshBasicMaterial : T.MeshStandardMaterial);
  const initial = kind === 'frame' ? frameTexture(t, f) : null;
  const texture = initial?.texture ?? video(t, f), slot = kind === 'video' ? 'map' : 'alphaMap';
  f.material[slot] = texture;
  assert.equal(f.material.isNodeMaterial, undefined); assert.equal(hasThreeNodeProgram(f.material), false);
  await f.renderer.init(); f.renderer.render(f.scene, f.camera);
  if (initial) initial.frame.close(); else texture.image.pixels.fill(53);
  f.renderer.render(f.scene, f.camera);
  let next;
  if (initial) {
    next = new f.host.VideoFrame(new Uint8Array(32).fill(91), {codedWidth: 4, codedHeight: 2}); texture.setFrame(next);
  } else texture.image.frame(91);
  f.renderer.render(f.scene, f.camera);
  if (next) next.close(); else texture.image.pixels.fill(127);
  await f.renderer.waitForGPU();
  const rendered = draws(f); assert.equal(rendered.length, 3);
  assert.deepEqual(rendered.map(draw => uploaded(f, view(draw).texture).pixels[0]), [17, 17, 91]);
  assert.equal(view(rendered[0]).texture, view(rendered[1]).texture);
  assert.notEqual(view(rendered[1]).texture, view(rendered[2]).texture);
  assert.ok(f.captures.every(frame => frame.draws.every(draw => draw.binding.nodeProgram)));
  assert.equal(f.material[slot], texture); assert.equal(hasThreeNodeProgram(f.material), false);
  if (initial) { assert.equal(initial.frame.closeCalls, 1); assert.equal(next.closeCalls, 1); }
});

test('a paused video map retains its object UVs until the next frame publication', async t => {
  const f = fixture(t, {}, T.MeshBasicMaterial), texture = video(t, f);
  f.material.map = texture; await f.renderer.init();
  const left = .21875, right = .78125;
  for (const x of [left, right, left]) {
    texture.offset.x = x; f.renderer.render(f.scene, f.camera);
    assert.equal(texture.matrix.elements[6], x);
  }
  texture.image.frame(91); f.renderer.render(f.scene, f.camera);
  await f.renderer.waitForGPU();
  const offsets = f.captures.flatMap(frame => frame.draws).map(draw => draw.nodeUniforms
    .flatMap(bytes => [...new Float32Array(bytes.buffer, bytes.byteOffset, bytes.byteLength / 4)])
    .filter(x => x === left || x === right));
  assert.deepEqual(offsets, [[left], [right], [right], [left]]);
  assert.deepEqual(draws(f).map(draw => uploaded(f, view(draw).texture).pixels[0]), [17, 17, 17, 91]);
});

for (const nodes of [false, true]) test(`first ${nodes ? 'node' : 'ordinary'} frame upload precedes after-render and can close the caller frame`, async t => {
  const f = fixture(t, {}, nodes ? T.MeshBasicNodeMaterial : T.MeshBasicMaterial);
  const {texture, frame} = frameTexture(t, f), events = [];
  if (nodes) sample(f, texture); else f.material.map = texture;
  f.object.onBeforeRender = () => events.push('before');
  f.object.onAfterRender = () => events.push('after');
  texture.onUpdate = function (value) {
    assert.equal(value, texture); assert.equal(this, texture);
    events.push(['upload', f.copies.length, f.copies[0]?.pixels[0]]);
    frame.close();
  };
  await f.renderer.init();
  f.renderer.render(f.scene, f.camera);
  assert.deepEqual(events, ['before', ['upload', 1, 17], 'after']);
  f.renderer.render(f.scene, f.camera);
  await f.renderer.waitForGPU();
  assert.deepEqual(events, ['before', ['upload', 1, 17], 'after', 'before', 'after']);
  assert.equal(f.copies.length, 1); assert.equal(frame.closeCalls, 1);
  assert.deepEqual(draws(f).map(draw => view(draw).texture.pixels[0]), [17, 17]);
});

test('a native canvas hook can repaint and resize after the real copy without changing queued draws', async t => {
  const f = fixture(t, {}, T.MeshBasicMaterial), canvas = new f.host.Canvas();
  const texture = f.material.map = new T.CanvasTexture(canvas), events = [];
  texture.generateMipmaps = false; t.after(() => texture.dispose());
  texture.onUpdate = () => {
    events.push(f.copies.at(-1).pixels[0]);
    canvas.width = 8; canvas.pixels = new Uint8Array(64).fill(93);
  };
  await f.renderer.init();
  f.renderer.render(f.scene, f.camera);
  assert.deepEqual(events, [17]); assert.equal(f.copies[0].source.source, canvas);
  f.renderer.render(f.scene, f.camera);
  assert.equal(f.copies.length, 1);
  texture.needsUpdate = true;
  f.renderer.render(f.scene, f.camera);
  assert.deepEqual(events, [17, 93]);
  await f.renderer.waitForGPU();
  assert.deepEqual(draws(f).map(draw => view(draw).texture.pixels[0]), [17, 17, 93]);
  assert.equal(f.renderer._getSampledTextureInputs().diagnostics.snapshotBytes, 0);
});

test('a refused native canvas copy leaves the same version retryable without calling its upload hook', async t => {
  const f = fixture(t, {}, T.MeshBasicMaterial), canvas = new f.host.Canvas();
  const texture = f.material.map = new T.CanvasTexture(canvas), uploads = [];
  texture.generateMipmaps = false; texture.onUpdate = () => uploads.push(texture.version);
  t.after(() => texture.dispose()); await f.renderer.init();
  canvas.tainted = true;
  assert.throws(() => f.renderer.render(f.scene, f.camera), {name: 'SecurityError'});
  assert.deepEqual(uploads, []); assert.equal(f.copies.length, 0);
  assert.equal(f.renderer.info.memoryMap.has(texture), false);
  canvas.tainted = false; canvas.pixels.fill(53);
  f.renderer.render(f.scene, f.camera); await f.renderer.waitForGPU();
  assert.deepEqual(uploads, [texture.version]); assert.equal(f.copies.length, 1);
  assert.equal(view(draws(f)[0]).texture.pixels[0], 53);
});

test('first upload hook precedes the source disposal listener and publishes exactly once', async t => {
  const f = fixture(t), {texture} = frameTexture(t, f), events = [];
  sample(f, texture); await f.renderer.init();
  texture.addEventListener('dispose', () => events.push('dispose'));
  texture.onUpdate = () => { events.push('upload'); texture.dispose(); };
  f.renderer.render(f.scene, f.camera); f.renderer.render(f.scene, f.camera);
  assert.deepEqual(events, ['upload', 'dispose']); assert.ok(f.renderer.info.memoryMap.has(texture));
  await f.renderer.waitForGPU();
  assert.equal(f.copies.length, 1); assert.equal(draws(f).length, 2);
  texture.dispose(); assert.equal(f.renderer.info.memoryMap.has(texture), false);
});

test('queued VideoFrameTexture versions survive public close and never close or replace caller frames', async t => {
  const f = fixture(t), {texture, frame: first} = frameTexture(t, f), updates = [];
  texture.onUpdate = value => updates.push(value); sample(f, texture); await f.renderer.init();
  f.renderer.render(f.scene, f.camera); first.close();
  f.renderer.render(f.scene, f.camera);
  const second = new f.host.VideoFrame(new Uint8Array(32).fill(73), {codedWidth: 4, codedHeight: 2}); texture.setFrame(second);
  f.renderer.render(f.scene, f.camera); second.close(); await f.renderer.waitForGPU();
  const native = draws(f).map(draw => view(draw).texture); assert.equal(native[0], native[1]); assert.notEqual(native[1], native[2]);
  assert.ok(uploaded(f, native[0]).pixels.every(v => v === 17)); assert.ok(uploaded(f, native[2]).pixels.every(v => v === 73));
  assert.deepEqual(updates, [texture, texture]); assert.equal(first.closeCalls, 1); assert.equal(second.closeCalls, 1);
  assert.equal(texture.image, second); f.renderer.dispose();
  assert.ok(f.host.owned.every(value => value.closeCalls === 1)); assert.equal(f.renderer._nodeCaptureBytes, 0);
});

test('VideoFrameTexture aliases keep independent requested frames and upload callbacks', async t => {
  const f = fixture(t), {texture: a, frame: first} = frameTexture(t, f), b = a.clone(), updates = [];
  t.after(() => b.dispose()); a.onUpdate = () => updates.push('a'); b.onUpdate = () => updates.push('b');
  assert.equal(a.source, b.source); assert.equal(a.version, b.version);
  await f.renderer.init(); sample(f, a); f.renderer.render(f.scene, f.camera);
  sample(f, b); f.renderer.render(f.scene, f.camera); first.close();
  const second = new f.host.VideoFrame(new Uint8Array(32).fill(73), {codedWidth: 4, codedHeight: 2}); b.setFrame(second);
  f.renderer.render(f.scene, f.camera); second.close(); sample(f, a); f.renderer.render(f.scene, f.camera);
  await f.renderer.waitForGPU();
  const native = draws(f).map(draw => view(draw).texture);
  assert.deepEqual(native.map(texture => uploaded(f, texture).pixels[0]), [17, 17, 73, 17]);
  assert.notEqual(native[0], native[1]); assert.equal(native[0], native[3]);
  assert.deepEqual(updates, ['a', 'b', 'b']); assert.deepEqual([a.version, b.version], [1, 2]);
  assert.equal(a.source, b.source); f.renderer.dispose();
  assert.ok(f.host.owned.every(frame => frame.closeCalls === 1));
});

test('shared media bindings refresh only from the same texture accepted version', async t => {
  const f = fixture(t), {texture: a, frame: first} = frameTexture(t, f), updates = [];
  a.onUpdate = () => updates.push('a'); await f.renderer.init();
  const owner = f.renderer._getSampledTextureInputs(), bind = texture => ({texture, isSampledTexture: true, isSampler: true});
  const old = owner.captureBinding(bind(a)); assert.equal(owner.resolve(old).texture.pixels[0], 17); first.close();
  const next = new f.host.VideoFrame(new Uint8Array(32).fill(91), {codedWidth: 4, codedHeight: 2}); a.setFrame(next);
  const requested = owner.captureBinding(bind(a)), refreshed = owner.captureShared(old); next.close();
  assert.ok(refreshed); assert.equal(owner.resolve(refreshed), owner.resolve(requested));
  assert.equal(owner.resolve(refreshed).texture.pixels[0], 91);
  const beforeAlias = owner.diagnostics.snapshotBytes, failure = new Error('application upload callback');
  const b = a.clone(), other = new f.host.VideoFrame(new Uint8Array(32).fill(73), {codedWidth: 4, codedHeight: 2});
  t.after(() => b.dispose()); b.onUpdate = () => { updates.push('b'); throw failure; }; b.setFrame(other);
  const alias = owner.captureBinding(bind(b)); other.close();
  assert.throws(() => owner.captureDispatch(() => owner.resolve(alias)), error => error === failure);
  assert.equal(owner.resolve(alias).texture.pixels[0], 73);
  const retained = owner.captureShared(old); assert.equal(owner.resolve(retained), owner.resolve(requested));
  assert.equal(owner.resolve(old).texture.pixels[0], 17); assert.equal(owner.captureShared(requested), null);
  assert.deepEqual(updates, ['a', 'a', 'b']);
  b.dispose(); assert.equal(owner.diagnostics.snapshotBytes, beforeAlias);
  for (const lease of [old, requested, refreshed, alias, retained]) owner.release(lease);
  a.dispose(); b.dispose(); assert.equal(owner.diagnostics.snapshotBytes, 0);
  assert.ok(f.host.owned.every(frame => frame.closeCalls === 1));
});

for (const callbacks of [true, false]) test(`native video upload requests preserve ${callbacks ? 'rVFC' : 'manual'} versions without calling fallback updates`, async t => {
  const f = fixture(t), texture = video(t, f, {callbacks}), image = texture.image; sample(f, texture); await f.renderer.init();
  const requested = image.requests; f.renderer.render(f.scene, f.camera);
  image.pixels.fill(53); image.currentTime = 3; f.renderer.render(f.scene, f.camera);
  image.pixels.fill(91); if (callbacks) image.frame(91); else texture.needsUpdate = true;
  f.renderer.render(f.scene, f.camera); image.pixels.fill(127); await f.renderer.waitForGPU();
  const native = draws(f).map(draw => view(draw).texture);
  assert.equal(native[0], native[1]); assert.notEqual(native[1], native[2]);
  assert.ok(uploaded(f, native[0]).pixels.every(v => v === 17)); assert.ok(uploaded(f, native[2]).pixels.every(v => v === 91));
  assert.equal(texture.version, 2); assert.equal(image.requests, requested + Number(callbacks)); assert.equal(image.cancellations, 0);
  assert.equal(image.paused, true); assert.equal(image.playbackRate, 1);
});

test('version-zero native media uses the pinned 1x1 default until its first upload request', async t => {
  const f = fixture(t), texture = video(t, f, {requested: false}); sample(f, texture); await f.renderer.init();
  f.renderer.render(f.scene, f.camera); texture.image.frame(81); f.renderer.render(f.scene, f.camera); await f.renderer.waitForGPU();
  const native = draws(f).map(draw => view(draw).texture);
  assert.deepEqual(native.map(value => [value.width, value.height]), [[1, 1], [4, 2]]);
  assert.equal(uploaded(f, native[0]), undefined); assert.equal(f.copies.length, 1); assert.ok(f.copies[0].pixels.every(v => v === 81));
});

test('native video pauses acknowledge each request without capturing the unavailable frame', async t => {
  const f = fixture(t), texture = video(t, f), image = texture.image;
  const seeds = [], encode = f.device.createCommandEncoder;
  f.device.createCommandEncoder = () => ({...encode(), copyTextureToTexture(from, to) { seeds.push([from.texture, to.texture]); }});
  let calls = 0; texture.onUpdate = () => calls++;
  sample(f, texture); await f.renderer.init();
  f.renderer.render(f.scene, f.camera);
  texture.source.dataReady = false; image.tainted = true;
  image.frame(44); f.renderer.render(f.scene, f.camera);
  texture.source.dataReady = true; f.renderer.render(f.scene, f.camera);
  image.tainted = false; image.frame(93); f.renderer.render(f.scene, f.camera);
  await f.renderer.waitForGPU();
  const native = draws(f).map(draw => view(draw).texture);
  assert.equal(calls, 3); assert.equal(native[1], native[2]);
  assert.deepEqual(seeds, [[native[0], native[1]]]);
  assert.deepEqual(native.map(texture => texture.format), Array(4).fill('rgba8unorm-srgb'));
  assert.deepEqual(f.copies.map(copy => copy.pixels[0]), [17, 93]);
  assert.equal(f.host.owned.length, 2); assert.equal(texture.image, image);
});

for (const reject of [false, true])
test(`VideoFrameTexture keeps its allocation when the host ${reject ? 'rejects' : 'accepts'} a smaller frame`, async t => {
  const f = fixture(t), {texture, frame} = frameTexture(t, f);
  const seeds = [], encode = f.device.createCommandEncoder;
  f.device.createCommandEncoder = () => ({...encode(), copyTextureToTexture(from, to) {
    seeds.push([from.texture, to.texture]); to.texture.pixels = from.texture.pixels?.slice();
  }});
  let attempts = 0, updates = 0;
  texture.onUpdate = () => updates++;
  const copy = f.device.queue.copyExternalImageToTexture;
  f.device.queue.copyExternalImageToTexture = (source, destination, size) => {
    attempts++;
    if (reject && source.source.displayWidth < size[0]) throw new DOMException('Source too small', 'OperationError');
    copy(source, destination, size);
  };
  texture.source.dataReady = false; sample(f, texture); await f.renderer.init();
  f.renderer.render(f.scene, f.camera); frame.close();
  assert.equal(f.host.owned.length, 1);
  const next = (width, value) => {
    const image = new f.host.VideoFrame(new Uint8Array(8 * width).fill(value), {codedWidth: width, codedHeight: 2});
    texture.setFrame(image); f.renderer.render(f.scene, f.camera); image.close();
  };
  texture.source.dataReady = true;
  next(6, 34); next(2, 51);
  await f.renderer.waitForGPU();
  texture.dispose(); next(2, 77); await f.renderer.waitForGPU();
  const native = draws(f).map(draw => view(draw).texture);
  assert.deepEqual(native.map(image => [image.width, image.height]), [[4, 2], [4, 2], [4, 2], [2, 2]]);
  assert.deepEqual(seeds, [[native[1], native[2]]]);
  assert.equal(attempts, 3); assert.equal(updates, 4);
  assert.deepEqual(native.slice(1).map(image => image.pixels[0]), [34, reject ? 34 : 51, 77]);
  assert.deepEqual(f.copies.map(copy => copy.size), reject ? [[4, 2], [2, 2]] : [[4, 2], [4, 2], [2, 2]]);
  f.renderer.dispose(); assert.ok(f.host.owned.every(frame => frame.closeCalls === 1));
});

for (const generate of [true, false]) test(`native video with mip filtering keeps ${generate ? 'generated levels per frame' : 'one level'}`, async t => {
  const f = fixture(t), texture = video(t, f);
  texture.generateMipmaps = generate; texture.minFilter = T.LinearMipmapLinearFilter;
  f.device.createRenderPipeline = descriptor => ({...descriptor, getBindGroupLayout: () => ({})});
  sample(f, texture); await f.renderer.init();
  f.renderer.render(f.scene, f.camera); f.renderer.render(f.scene, f.camera);
  texture.image.frame(54); f.renderer.render(f.scene, f.camera);
  await f.renderer.waitForGPU();
  const native = draws(f).map(draw => view(draw).texture);
  assert.equal(native[0], native[1]); assert.notEqual(native[1], native[2]);
  assert.deepEqual(native.map(image => image.mipLevelCount), Array(3).fill(generate ? 3 : 1));
  assert.deepEqual(f.copies.map(copy => copy.pixels[0]), [17, 54]);
  const mips = f.device.snapshots.flat().filter(draw => draw.pipeline.label?.endsWith('/mips'));
  assert.equal(mips.length, generate ? 4 : 0);
  assert.equal(texture.generateMipmaps, generate);
});

test('paused VideoFrameTexture preserves every generated mip without processing detached frames', async t => {
  const f = fixture(t), {texture, frame} = frameTexture(t, f);
  texture.generateMipmaps = true; texture.minFilter = T.LinearMipmapLinearFilter;
  const levels = [], encode = f.device.createCommandEncoder;
  f.device.createCommandEncoder = () => ({...encode(), copyTextureToTexture(from, to) { levels.push([from.mipLevel, to.mipLevel]); }});
  f.device.createRenderPipeline = descriptor => ({...descriptor, getBindGroupLayout: () => ({})});
  let updates = 0; texture.onUpdate = () => updates++;
  sample(f, texture); await f.renderer.init();
  f.renderer.render(f.scene, f.camera); frame.close();
  texture.source.dataReady = false; texture.needsUpdate = true;
  f.renderer.render(f.scene, f.camera);
  texture.source.dataReady = true; f.renderer.render(f.scene, f.camera);
  const next = new f.host.VideoFrame(new Uint8Array(32).fill(93), {codedWidth: 4, codedHeight: 2});
  texture.setFrame(next); f.renderer.render(f.scene, f.camera); next.close();
  await f.renderer.waitForGPU();
  assert.equal(updates, 3);
  assert.deepEqual(levels, [[0, 0], [1, 1], [2, 2]]);
  assert.deepEqual(f.copies.map(copy => copy.pixels[0]), [17, 93]);
  assert.equal(f.device.snapshots.flat().filter(draw => draw.pipeline.label?.endsWith('/mips')).length, 4);
  f.renderer.dispose(); assert.ok(f.host.owned.every(frame => frame.closeCalls === 1));
});

test('a temporarily starved native video retains its captured image across acknowledged requests', async t => {
  const f = fixture(t), texture = video(t, f), image = texture.image; sample(f, texture); await f.renderer.init();
  f.renderer.render(f.scene, f.camera); image.readyState = 1; image.pixels.fill(67); texture.needsUpdate = true;
  f.renderer.render(f.scene, f.camera); image.readyState = 2; image.frame(93); f.renderer.render(f.scene, f.camera);
  await f.renderer.waitForGPU();
  assert.deepEqual(draws(f).map(draw => uploaded(f, view(draw).texture).pixels[0]), [17, 17, 93]);
});

for (const frames of [false, true])
test(`HTML video with ${frames ? 'a narrower WebCodecs frame' : 'no WebCodecs'} snapshots directly and acknowledges in FIFO order`, async t => {
  const f = fixture(t, {frames}), texture = video(t, f); sample(f, texture); await f.renderer.init();
  if (frames) texture.image.frameWidth = 3;
  const callbacks = []; texture.onUpdate = () => callbacks.push(texture);
  const sampler = new SourceSampler('video', {value: texture});
  assert.equal(sampler.update(), true);
  f.renderer.render(f.scene, f.camera); texture.image.pixels.fill(53); texture.wrapS = T.RepeatWrapping;
  assert.equal(sampler.update(), false);
  f.renderer.render(f.scene, f.camera); texture.image.frame(91);
  assert.equal(sampler.update(), true);
  f.renderer.render(f.scene, f.camera);
  texture.image.pixels.fill(127);
  assert.deepEqual(f.copies.map(copy => copy.pixels[0]), [17, 91]);
  assert.ok(f.copies.every(copy => copy.source.source === texture.image));
  assert.ok(f.host.owned.every(frame => frame.closeCalls === 1));
  assert.equal(f.renderer._getSampledTextureInputs().diagnostics.snapshotBytes, 0);
  assert.deepEqual(callbacks, [texture, texture]);
  await f.renderer.waitForGPU();
  assert.deepEqual(callbacks, [texture, texture]);
  assert.deepEqual(draws(f).map(draw => uploaded(f, view(draw).texture).pixels[0]), [17, 17, 91]);
  assert.equal(f.copies.length, 2, 'a sampler edit cannot upload another video frame');
  assert.deepEqual(draws(f).map(draw => entries(draw).find(entry => entry.resource?.addressModeU).resource.addressModeU),
    ['clamp-to-edge', 'clamp-to-edge', 'repeat']);
  f.renderer.dispose(); assert.ok(f.copies.every(copy => copy.destination.texture.destroyed));
});

test('a starved request without WebCodecs seeds from the previous GPU frame without reading the live video', async t => {
  const f = fixture(t, {frames: false}), texture = video(t, f), updates = [];
  const encode = f.device.createCommandEncoder;
  f.device.createCommandEncoder = () => ({...encode(), copyTextureToTexture(from, to) {
    to.texture.pixels = from.texture.pixels.slice();
  }});
  texture.onUpdate = () => updates.push(texture); sample(f, texture); await f.renderer.init();
  f.renderer.render(f.scene, f.camera);
  texture.image.readyState = 1; texture.image.pixels.fill(67); texture.needsUpdate = true;
  f.renderer.render(f.scene, f.camera); assert.equal(f.copies.length, 1);
  await f.renderer.waitForGPU();
  assert.deepEqual(draws(f).map(draw => view(draw).texture.pixels[0]), [17, 17]);
  assert.deepEqual(updates, [texture, texture]); f.renderer.dispose();
  assert.equal(texture.image.cancellations, 0);
});

test('rejected capture rolls back owned frames without closing the application source', async t => {
  const f = fixture(t), {texture, frame} = frameTexture(t, f); await f.renderer.init();
  const owner = f.renderer._getSampledTextureInputs(), sentinel = new Error('rejected queued draw');
  assert.throws(() => owner.captureDispatch(() => {
    owner.captureBinding({texture, isSampledTexture: true, isSampler: true}); throw sentinel;
  }), error => error === sentinel);
  assert.equal(frame.closeCalls, 0); assert.equal(f.host.owned[1].closeCalls, 1); assert.equal(owner.diagnostics.snapshotBytes, 0);
});

test('disposing a renderer retires the acknowledged video copy without touching playback or replaying the hook', async t => {
  const f = fixture(t, {frames: false}), texture = video(t, f); sample(f, texture); await f.renderer.init();
  let calls = 0; texture.onUpdate = () => calls++;
  f.renderer.render(f.scene, f.camera); assert.equal(calls, 1);
  const idle = f.renderer.waitForGPU(); f.renderer.dispose();
  await assert.rejects(idle);
  assert.equal(calls, 1); assert.equal(texture.image.cancellations, 0); assert.equal(f.copies.length, 1);
  assert.equal(f.copies[0].destination.texture.destroyed, true);
});

test('rejecting a draw retires its GPU video snapshot and retries the same version from current pixels', async t => {
  const f = fixture(t, {frames: false}), texture = video(t, f); sample(f, texture); await f.renderer.init();
  const owner = f.renderer._getSampledTextureInputs(), sentinel = new Error('rejected draw');
  let calls = 0; texture.onUpdate = () => calls++;
  assert.throws(() => owner.captureDispatch(() => {
    owner.captureBinding({texture, isSampledTexture: true}); throw sentinel;
  }), error => error === sentinel);
  assert.equal(f.copies[0].destination.texture.destroyed, true);
  assert.equal(owner.diagnostics.versions, 0); assert.equal(calls, 0);
  texture.image.pixels.fill(61);
  f.renderer.render(f.scene, f.camera); await f.renderer.waitForGPU();
  assert.deepEqual(f.copies.map(copy => copy.pixels[0]), [17, 61]);
  assert.equal(calls, 1);
});

test('a detached video read retains the captured GPU image through disposal before resolution', async t => {
  const f = fixture(t, {frames: false}), texture = video(t, f); await f.renderer.init();
  const owner = f.renderer._getSampledTextureInputs(), lease = owner.captureDetachedBinding(texture);
  const target = f.copies[0].destination.texture;
  texture.dispose(); texture.image.pixels.fill(93);
  assert.notEqual(target.destroyed, true);
  assert.equal(owner.resolve(lease).texture, target);
  assert.equal(target.pixels[0], 17); assert.equal(f.copies.length, 1);
  owner.release(lease);
  assert.equal(target.destroyed, true);
});

test('renderer teardown cancels a disposed queued map without closing its caller frame', async t => {
  const f = fixture(t, {}, T.MeshBasicMaterial), {texture, frame} = frameTexture(t, f);
  f.material.map = texture; await f.renderer.init();
  const inputs = f.renderer._getSampledTextureInputs();
  f.renderer.render(f.scene, f.camera); const idle = f.renderer.waitForGPU(); texture.dispose();
  assert.equal(f.host.owned.length, 2); assert.equal(f.host.owned[1].closeCalls, 0);
  f.renderer.dispose(); await assert.rejects(idle);
  assert.equal(f.copies.length, 0); assert.equal(frame.closeCalls, 0); assert.equal(f.host.owned[1].closeCalls, 1);
  assert.equal(inputs.diagnostics.snapshotBytes, 0); frame.close();
});

for (const frames of [true, false]) test(`native ${frames ? 'VideoFrame' : 'direct video'} capture preserves cross-origin refusal`, async t => {
  const f = fixture(t, {frames}), texture = video(t, f); texture.image.tainted = true; sample(f, texture); await f.renderer.init();
  const owner = f.renderer._getSampledTextureInputs();
  await assert.rejects(f.renderer.renderAsync(f.scene, f.camera), {name: 'SecurityError'});
  assert.equal(f.copies.length, 0); assert.equal(draws(f).length, 0);
  texture.image.tainted = false; texture.image.frame(73);
  await f.renderer.renderAsync(f.scene, f.camera);
  assert.equal(f.copies[0].pixels[0], 73);
  texture.dispose(); assert.equal(owner.diagnostics.snapshotBytes, 0);
});

test('a VideoFrameTexture flag cannot disguise an ordinary data texture', async t => {
  const f = fixture(t), texture = new T.DataTexture(new Uint8Array([17, 17, 17, 255]), 1, 1);
  texture.isVideoFrameTexture = true; texture.needsUpdate = true; sample(f, texture);
  t.after(() => texture.dispose()); await f.renderer.init();
  await assert.rejects(f.renderer.renderAsync(f.scene, f.camera), {code: 'THREE_NODE_PROGRAM_TEXTURE'});
  assert.equal(f.copies.length, 0); assert.equal(draws(f).length, 0); assert.equal(f.host.owned.length, 0);
});
