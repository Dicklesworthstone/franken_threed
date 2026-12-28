/** Real facade/scene/program owners with a recording GPU. Set
 * F3D_TEST_RUNTIME_PACKAGE to generated f3d_runtime.js/Wasm for the actual Rust
 * ABI; the default fixture isolates the host connection without a Rust build. */
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import * as N from '../../upstream/three.js/src/Three.WebGPU.js';
import * as G from '../../upstream/three.js/build/three.module.js';
import {createWebGPURendererClass, createWebGLRendererClass} from './three_renderer.mjs';
import {createRustUniformPageOwner} from './rust_uniform_pages.mjs';
import {createProgramUniformArena} from './animation_program_uniforms.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';

function hostRuntime() {
  return {WasmUniformPageAllocator: class {
    constructor(alignment, maxBytes) {
      assert.equal(typeof alignment, 'bigint'); assert.equal(typeof maxBytes, 'bigint');
      this.alignment = Number(alignment); this.pages = []; this.freed = false;
    }
    add_pages(capacities) { assert.equal(this.freed, false); this.pages.push(...Array.from(capacities, size => ({size, used: 0}))); }
    allocate(bytes) {
      assert.equal(this.freed, false);
      for (const [index, page] of this.pages.entries()) {
        const offset = Math.ceil(page.used / this.alignment) * this.alignment;
        if (offset + bytes > page.size) continue;
        page.used = offset + bytes; return Uint32Array.of(index, offset);
      }
      return new Uint32Array();
    }
    allocate_run(stride, count) {
      assert.equal(stride % this.alignment, 0); assert.ok(count > 0);
      const result = this.allocate(stride * count);
      return result.length ? Uint32Array.of(result[0], result[1], stride, count) : result;
    }
    begin() { assert.equal(this.freed, false); for (const page of this.pages) page.used = 0; }
    free() { assert.equal(this.freed, false); this.freed = true; }
  }};
}

let runtimePromise;
function runtime() {
  return runtimePromise ??= (async () => {
    if (!process.env.F3D_TEST_RUNTIME_PACKAGE) return hostRuntime();
    const root = path.resolve(process.env.F3D_TEST_RUNTIME_PACKAGE);
    const wasm = await import(pathToFileURL(path.join(root, 'f3d_runtime.js')).href);
    const instance = await wasm.default({module_or_path: fs.readFileSync(path.join(root, 'f3d_runtime_bg.wasm'))});
    assert.ok(instance.memory instanceof WebAssembly.Memory, 'execute the compiled runtime, not a JS allocator fixture');
    return wasm;
  })();
}
const drain = async renderer => { while (renderer._drain) await renderer._drain; };
const colors = [[.125, .375, .625], [.875, .625, .375], [.25, .5, .75]];

function fixture(t, family, loadRustCore, extra = {}) {
  const T = family === 'essl' ? G : N, device = geometryDevice();
  Object.assign(device.limits, {maxTextureDimension2D: 8192, maxTextureArrayLayers: 256, maxBindingsPerBindGroup: 1000});
  device.createTexture = descriptor => ({dimension: '2d', depthOrArrayLayers: 1, sampleCount: 1, ...descriptor,
    width: descriptor.size.width ?? descriptor.size[0], height: descriptor.size.height ?? descriptor.size[1],
    createView(options = {}) { return {texture: this, ...options}; }, destroy() { this.destroyed = true; }});
  device.createSampler = descriptor => ({...descriptor}); device.queue.writeTexture = () => {};
  device.createRenderPipeline = descriptor => ({...descriptor, getBindGroupLayout: index => ({index})});
  let configured;
  const canvas = {width: 32, height: 24, style: {}, getContext: () => ({configure(value) { configured = value; }, unconfigure() {},
    getCurrentTexture: () => device.createTexture({size: [32, 24], format: configured.format, usage: configured.usage})})};
  const factory = family === 'essl' ? createWebGLRendererClass : createWebGPURendererClass;
  const Renderer = factory(T, {maxDraws: 8, maxBindings: 16, loadRustCore, ...extra}), renderer = new Renderer({canvas, device});
  renderer.outputColorSpace = T.LinearSRGBColorSpace;
  const tint = new T.Color(...colors[0]);
  const material = family !== 'essl' ? new T.MeshBasicNodeMaterial() : new T.ShaderMaterial({
    glslVersion: T.GLSL3, uniforms: {rustTint: {value: tint}},
    vertexShader: 'void main() { gl_Position = vec4(position, 1.); }',
    fragmentShader: 'precision highp float; uniform vec3 rustTint; out vec4 color; void main() { color = vec4(rustTint, 1.); }',
  });
  if (family === 'node') material.fragmentNode = N.TSL.vec4(N.TSL.uniform(tint).setName('rustTint'), 1);
  if (family === 'fixed') material.color = tint;
  const scene = new T.Scene(), camera = new T.PerspectiveCamera(50, 1, .1, 30); camera.position.z = 4;
  const geometry = new T.PlaneGeometry(), objects = [new T.Mesh(geometry, material), new T.Mesh(geometry, material)];
  for (const object of objects) { object.frustumCulled = false; scene.add(object); }
  t.after(() => { renderer.dispose(); material.dispose(); geometry.dispose(); });
  return {T, Renderer, renderer, device, canvas, material, scene, camera, tint, objects};
}

function tintDraws(device) {
  return device.snapshots.flat().filter(draw => draw.streams.size && draw.pipeline.fragment?.module.code.includes('rustTint'));
}
function selectedTint(draw) {
  const found = [];
  for (const {group, offsets} of draw.groups.values()) {
    let dynamic = 0;
    for (const entry of group.entries) {
      const resource = entry.resource, buffer = resource?.buffer;
      if (!buffer || !(buffer.usage & 64)) continue;
      const layout = group.layout.entries?.find(value => value.binding === entry.binding);
      const offset = (resource.offset ?? 0) + (layout?.buffer?.hasDynamicOffset ? offsets[dynamic++] : 0);
      const bytes = draw.contents.get(buffer), size = resource.size ?? bytes.byteLength - offset;
      const values = new Float32Array(bytes.buffer, bytes.byteOffset + offset, size / 4);
      for (const color of colors) for (let i = 0; i < values.length - 2; i++)
        if (color.every((value, j) => value === values[i + j])) found.push(color);
    }
  }
  assert.equal(found.length, 1, 'each logical draw selects one accepted uniform color'); return found[0];
}

test('wide runs cross full pages but keep earlier gaps available for smaller packets', async t => {
  const rust = createRustUniformPageOwner(await runtime());
  t.after(() => rust.dispose());
  function record(createUniformPageAllocator) {
    const device = geometryDevice();
    device.limits.maxBufferSize = 2048;
    const arena = createProgramUniformArena(device, {maxDraws: 12, initialDraws: 1, maxBytes: 6144, label: 'wide',
      createUniformPageAllocator, fail(code, message) { throw Error(code + message); },
      scoped: (d, fn) => ({value: fn(), errors: Promise.resolve()})});
    const full = Array(12).fill(336);
    // Three wide draws on page two leave 512 bytes. A larger draw must
    // skip to page three, then its smaller successors can use page two.
    const mixed = [...full.slice(0, 7), 896, 16, 336, 16];
    const frames = [];
    for (const sequence of [full, full, mixed, mixed, full]) {
      arena.begin();
      frames.push(sequence.map((size, i) => {
        const block = arena.registerImmediate(size);
        arena.reserveAdditional(1);
        if (!frames.length) assert.equal(device.buffers.length, Math.ceil((i + 1) / 4));
        const bytes = new Uint8Array(size).fill(16 * frames.length + i + 1);
        const slice = arena.stage(block, bytes);
        return [device.buffers.indexOf(slice.resource.buffer), slice.offset];
      }));
      arena.write();
      if (createUniformPageAllocator && frames.length === 1)
        assert.equal(rust.getTelemetry().runReservations, 3, 'one reservation per full page');
    }
    arena.dispose();
    return {frames, writes: device.writes.map(w => [device.buffers.indexOf(w.buffer), w.offset, w.input])};
  }
  const scalar = record(null);
  assert.deepEqual(scalar.frames[2].slice(7), [[2, 0], [1, 1536], [2, 1024], [1, 1792]]);
  assert.deepEqual(record(rust.createUniformPageAllocator), scalar);
});

test('a warm bundle reuses its Rust prefix when a wider instanced group follows ordinary meshes', async t => {
  const f = fixture(t, 'node', runtime), group = new N.BundleGroup();
  const instances = new N.InstancedMesh(f.objects[0].geometry, f.material, 10);
  instances.frustumCulled = false;
  group.add(...f.objects, instances); f.scene.add(group); group.static = false;
  t.after(() => instances.dispose());
  await f.renderer.init();
  let calls;
  for (const color of colors) {
    f.tint.setRGB(...color);
    f.renderer.render(f.scene, f.camera); await drain(f.renderer);
    const info = f.renderer.info.f3d.rustCore;
    assert.ok(info.runReservations > 0);
    calls ??= info.wasmCalls;
    assert.equal(info.wasmCalls, calls, 'stable mixed-width frames must reuse every accepted slot');
    const draws = tintDraws(f.device).slice(-3);
    assert.deepEqual(draws.map(selectedTint), [color, color, color]);
    assert.equal(draws.at(-1).args[1], 10);
  }
});

for (const family of ['node', 'essl']) for (const warm of [false, true])
test(`${family} ${warm ? 'precompiled' : 'cold'} draws consume the Rust uniform planner and preserve queued values`, async t => {
  const wasm = await runtime(); let loads = 0;
  const f = fixture(t, family, async () => { loads++; return wasm; });
  // The WebGL-surface adapter already starts its async init in construction;
  // the modern source surface requires the caller's explicit init boundary.
  assert.equal(loads, family === 'node' ? 0 : 1); assert.equal(f.renderer.info.f3d.rustCore.initialized, false);
  await f.renderer.init(); await f.renderer.init(); assert.equal(loads, 1);
  if (warm) await f.renderer.compileAsync(f.scene, f.camera);
  // Native callbacks run during acceptance, while cold WebGL callbacks retain
  // their live preparation boundary. In either case each submitted draw must
  // retain its own value after subsequent callbacks overwrite the same Color.
  const sequence = [colors[0], colors[1], colors[1], colors[2]]; let callback = 0;
  for (const object of f.objects) object.onBeforeRender = () => f.tint.setRGB(...sequence[callback++ % sequence.length]);
  f.renderer.render(f.scene, f.camera);
  f.renderer.render(f.scene, f.camera); f.tint.setRGB(9, 9, 9); await drain(f.renderer);
  const draws = tintDraws(f.device); assert.equal(draws.length, 4); assert.equal(callback, 4);
  assert.deepEqual(draws.map(selectedTint), [colors[0], colors[1], colors[1], colors[2]]);
  const info = f.renderer.info.f3d.rustCore;
  assert.equal(info.component, 'program-uniform-allocation'); assert.equal(info.implementationOwner, 'rust-wasm-f3d-runtime');
  assert.ok(info.allocations >= 4); assert.ok(info.liveAllocators > 0);
  if (family === 'node') assert.ok(info.runReservations > 0, 'native program groups reserve contiguous object slots');
  const pages = f.device.buffers.filter(buffer => buffer.label?.includes('program-uniforms'));
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  const reused = f.renderer.info.f3d.rustCore, nextDraws = tintDraws(f.device).slice(4);
  assert.equal(reused.wasmCalls, info.wasmCalls, 'stable node/ESSL draws reuse the Rust plan without another ABI call');
  assert.ok(reused.planReuses > info.planReuses);
  assert.equal(callback, 6, 'allocation reuse must not omit or replay source callbacks');
  assert.deepEqual(nextDraws.map(selectedTint), [colors[0], colors[1]], 'reused offsets capture the new callback values');
  for (let i = 0; i < nextDraws.length; i++) {
    assert.deepEqual([...nextDraws[i].groups.keys()], [...draws[i].groups.keys()]);
    for (const [index, use] of nextDraws[i].groups) {
      assert.equal(use.group, draws[i].groups.get(index).group, 'published bind groups retain identity');
      assert.deepEqual(use.offsets, draws[i].groups.get(index).offsets, 'stable plans preserve recorded dynamic offsets');
    }
  }
  assert.deepEqual(f.device.buffers.filter(buffer => buffer.label?.includes('program-uniforms')), pages, 'warm draws retain GPU pages');
  f.renderer.dispose(); assert.equal(f.renderer.info.f3d.rustCore.liveAllocators, 0);
  assert.ok(pages.every(page => page.destroyed));
});

function fixedPackets(device) {
  return device.snapshots.flat().filter(draw => draw.streams.size && draw.pipeline.vertex.entryPoint === 'vertex_main')
    .flatMap(draw => {
      const {group, offsets} = draw.groups.get(0), resource = group.entries.find(entry => entry.binding === 0).resource;
      const layout = group.layout.entries.find(entry => entry.binding === 0).buffer;
      const storage = layout.type === 'read-only-storage', stride = layout.minBindingSize;
      const bytes = draw.contents.get(resource.buffer), first = storage ? draw.args[draw.indexed ? 4 : 3] : 0;
      return Array.from({length: storage ? draw.args[1] : 1}, (_, index) => {
        const offset = (resource.offset ?? 0) + (storage ? (first + index) * stride : offsets[0] ?? 0);
        const words = new Float32Array(bytes.buffer, bytes.byteOffset + offset, stride / 4);
        return {draw, buffer: resource.buffer, color: [...words.slice(16, 19)]};
      });
    });
}

for (const limit of ['maxStorageBuffersInVertexStage', 'maxStorageBuffersInFragmentStage', 'maxStorageBuffersPerShaderStage'])
test(`fixed draws preserve both frames using dynamic uniforms when ${limit} is zero`, async t => {
  const f = fixture(t, 'fixed', runtime);
  f.device.limits[limit] = 0;
  await f.renderer.init();
  f.renderer.render(f.scene, f.camera);
  f.tint.setRGB(...colors[1]);
  f.renderer.render(f.scene, f.camera);
  await f.renderer.waitForGPU();
  const packets = fixedPackets(f.device);
  assert.deepEqual(packets.map(p => p.color), [colors[0], colors[0], colors[1], colors[1]]);
  for (const {draw} of packets) {
    const {group, offsets} = draw.groups.get(0);
    const binding = group.layout.entries.find(e => e.binding === 0).buffer;
    assert.equal(binding.type, 'uniform');
    assert.equal(binding.hasDynamicOffset, true);
    assert.equal(offsets.length, 1);
  }
  assert.equal(f.renderer.info.f3d.rustCore.runReservations, 1);
});

for (const kind of ['MeshBasicMaterial', 'MeshBasicNodeMaterial']) for (const warm of [false, true])
test(`${kind} ${warm ? 'precompiled' : 'cold'} material draws execute Rust allocation and retain each frame`, async t => {
  const wasm = await runtime(), f = fixture(t, 'fixed', async () => wasm);
  if (kind === 'MeshBasicMaterial') {
    const material = new N.MeshBasicMaterial(); material.color = f.tint;
    for (const object of f.objects) object.material = material;
    t.after(() => material.dispose());
  }
  await f.renderer.init();
  if (warm) await f.renderer.compileAsync(f.scene, f.camera);
  f.renderer.render(f.scene, f.camera);
  f.tint.setRGB(...colors[1]);
  f.renderer.render(f.scene, f.camera);
  f.tint.setRGB(9, 9, 9); await drain(f.renderer);
  const packets = fixedPackets(f.device);
  assert.deepEqual(packets.map(packet => packet.color),
    [colors[0], colors[0], colors[1], colors[1]]);
  assert.equal(tintDraws(f.device).length, 0, 'ordinary materials keep the fixed shader owner');
  const info = f.renderer.info.f3d.rustCore;
  assert.equal(info.runReservations, 1, 'Rust plans the complete fixed arena once');
  assert.equal(info.allocations, 8, 'telemetry counts reserved slots, not frame reuse');
  assert.ok(info.liveAllocators > 0);
  const buffers = new Set(packets.map(packet => packet.buffer)); assert.equal(buffers.size, 1);
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  assert.equal(f.renderer.info.f3d.rustCore.wasmCalls, info.wasmCalls, 'later fixed frames need no allocator calls');
  assert.ok(fixedPackets(f.device).every(packet => buffers.has(packet.buffer)), 'later frames retain the fixed arena buffer');
  f.renderer.dispose(); assert.equal(f.renderer.info.f3d.rustCore.liveAllocators, 0);
  assert.ok([...buffers].every(buffer => buffer.destroyed));
});

test('disposal while the runtime loads rejects init and never creates a late allocator', async t => {
  let resolve, loads = 0;
  const f = fixture(t, 'node', () => { loads++; return new Promise(value => { resolve = value; }); });
  const initialized = f.renderer.init(); await Promise.resolve(); assert.equal(loads, 1);
  f.renderer.dispose(); await assert.rejects(initialized, /disposed/i);
  resolve(await runtime()); await Promise.resolve(); await Promise.resolve();
  assert.equal(f.renderer.info.f3d.rustCore.initialized, false);
  assert.equal(f.device.buffers.filter(buffer => buffer.label?.includes('program-uniforms')).length, 0);
});

test('missing runtime ABI fails initialization before a renderer can publish frames', async t => {
  const f = fixture(t, 'node', async () => ({}));
  await assert.rejects(f.renderer.init(), /RUST_CORE_WASM_ABI/);
  assert.equal(f.renderer.info.f3d.rustCore.initialized, false);
  assert.equal(f.device.submissions.length, 0);
});

for (const family of ['node', 'essl'])
test(`the browser runtime negotiates before issuing and drains cancelled device acquisition (${family})`, {timeout: 15000}, async t => {
  const wasm = await runtime();
  if (!wasm.start_probes) return t.skip('requires the full browser package');
  assert.equal(typeof wasm.f3d_request_device, 'function');
  const started = Promise.withResolvers(), late = Promise.withResolvers(), destroyed = [];
  const features = new Set(['timestamp-query']), limits = {maxBufferSize: 2**33, minUniformBufferOffsetAlignment: 256};
  const requests = [];
  const gpu = {requestAdapter: async () => ({features, limits, requestDevice(descriptor) {
    requests.push(descriptor);
    if (requests.length === 1) { started.resolve(); return late.promise; }
    return f.device;
  }})};
  const before = wasm.pump_turns();
  const f = fixture(t, family, runtime, {gpu, rustDevice: true});
  f.device.destroy = () => destroyed.push('current');
  await f.renderer.init();
  assert.equal(f.renderer.backend.device, f.device);
  assert.equal(f.renderer.info.f3d.devicePreparation, undefined);
  await f.renderer.dispose();
  assert.equal(wasm.pump_turns(), before, 'borrowing the device must not schedule a device request');
  assert.deepEqual(destroyed, []);
  const make = options => {
    const renderer = new f.Renderer({canvas: f.canvas, ...options});
    t.after(() => renderer.dispose());
    return renderer;
  };
  await assert.rejects(make({requiredFeatures: ['absent']}).init(), TypeError);
  await assert.rejects(make({requiredLimits: {maxBufferSize: 2**33 + 1}}).init(), {name: 'OperationError'});
  await assert.rejects(make({requiredLimits: {minUniformBufferOffsetAlignment: 128}}).init(), {name: 'OperationError'});
  assert.equal(requests.length, 0);
  const first = make(), pending = first.init(), concurrent = first.init();
  if (family === 'node') assert.notEqual(concurrent, pending, 'r186 async init adopts the shared result');
  else assert.equal(concurrent, pending);
  const cancelled = Promise.all([pending, concurrent].map(call =>
    assert.rejects(call, {code: 'F3D_RENDERER_DISPOSED'})));
  await started.promise;
  const suspended = wasm.pump_turns();
  assert.ok(suspended > before);
  const replacement = make({requiredLimits: limits}), ready = replacement.init();
  const disposed = first.dispose();
  if (family === 'essl') assert.equal(disposed, undefined, 'WebGL disposal stays synchronous');
  await disposed;
  await cancelled;
  await ready;
  assert.ok(wasm.pump_turns() > suspended);
  assert.deepEqual(requests[1], {requiredFeatures: [...features], requiredLimits: limits});
  late.resolve({destroy() { destroyed.push('late'); }});
  await new Promise(done => setImmediate(done));
  assert.deepEqual(destroyed, ['late']);
  assert.equal(first.backend.device, null);
  assert.equal(replacement.backend.device, f.device);
  assert.equal(replacement.info.f3d.devicePreparation, 'rust-wasm-asupersync');
  await replacement.dispose();
  assert.deepEqual(destroyed, ['late', 'current']);
});

test('an owned device lost on delivery notifies the app once before failed startup retires it', async t => {
  const wasm = await runtime();
  const events = [];
  const gpu = {requestAdapter: async () => ({
    features: new Set(), limits: {}, requestDevice: async () => f.device,
  })};
  const f = fixture(t, 'node', runtime, {gpu, rustDevice: !!wasm.f3d_request_device});
  const renderer = new f.Renderer({canvas: f.canvas});
  t.after(() => renderer.dispose());
  renderer.onDeviceLost = info => events.push([info.api, info.message, info.originalEvent]);
  f.device.destroy = () => events.push('destroy');
  f.device.lose();
  await assert.rejects(renderer.init(), {code: 'GPU_CANVAS_DEVICE_LOST'});
  assert.deepEqual(events, [['WebGPU', 'removed', await f.device.lost], 'destroy']);
  assert.equal(f.device.onuncapturederror, null);
  assert.equal(renderer.backend.device, null);
  assert.equal(renderer.initialized, false);
  assert.equal(f.device.submissions.length, 0);
});

for (const family of ['node', 'essl'])
test(`${family} device loss interrupts a pending shared runtime without cancelling a replacement renderer`, async t => {
  let resolve;
  const shared = new Promise(value => { resolve = value; });
  const f = fixture(t, family, () => shared), replacement = fixture(t, family, () => shared);
  const losses = [];
  let destroyed = 0;
  f.device.destroy = () => destroyed++;
  f.renderer.onDeviceLost = info => losses.push(info);
  const pending = f.renderer.init(), ready = replacement.renderer.init();
  let failure;
  pending.catch(error => { failure = error; });
  f.device.lose();
  // Only microtasks are needed for the loss notification and cleanup. Leave
  // the shared initializer unresolved until the old owner has actually exited.
  await new Promise(done => setImmediate(done));
  assert.equal(failure?.code, 'GPU_CANVAS_DEVICE_LOST');
  assert.deepEqual(losses.map(info => info.message), family === 'node' ? ['removed'] : []);
  resolve(await runtime());
  await ready;
  assert.equal(destroyed, 0);
  assert.equal(f.device.submissions.length, 0);
  assert.equal(f.renderer.info.f3d.rustCore.initialized, false);
  assert.equal(replacement.renderer.info.f3d.rustCore.initialized, true);
});

test('GPU callbacks remain live while runtime initialization is pending', async t => {
  let resolve;
  const f = fixture(t, 'node', () => new Promise(value => { resolve = value; }));
  const errors = [], losses = [];
  f.renderer.onError = info => errors.push(info); f.renderer.onDeviceLost = info => losses.push(info);
  const initialized = f.renderer.init();
  assert.equal(f.renderer.backend.device, null);
  await Promise.resolve(); // WebGPUBackend awaits the base backend before borrowing the device.
  assert.equal(typeof resolve, 'function', 'runtime initialization has started');
  assert.equal(typeof f.device.onuncapturederror, 'function');
  const event = {error: new Error('GPU failure during Wasm loading')};
  f.device.onuncapturederror(event); f.device.lose(); await Promise.resolve();
  assert.equal(errors[0].originalEvent, event); assert.equal(losses[0].message, 'removed');
  f.renderer.dispose(); await assert.rejects(initialized, /disposed/i);
  assert.equal(f.device.onuncapturederror, null);
  resolve(await runtime()); await Promise.resolve();
  assert.equal(f.renderer.info.f3d.rustCore.initialized, false);
});

test('source-selected backend construction never initializes the Rust runtime', async () => {
  let loads = 0;
  class Exact { constructor(parameters) { this.parameters = parameters; } }
  const Renderer = createWebGPURendererClass(N, {exactBackend: Exact, loadRustCore: async () => { loads++; return runtime(); }});
  const parameters = {forceWebGL: true}, renderer = new Renderer(parameters);
  assert.ok(renderer instanceof Exact); assert.equal(renderer.parameters, parameters); assert.equal(loads, 0);
});

test('independent arena owners share one runtime module and release only their own allocators', async () => {
  const wasm = await runtime(), first = createRustUniformPageOwner(wasm), second = createRustUniformPageOwner(wasm);
  const a = first.createUniformPageAllocator({alignment: 256, maxBytes: 4096});
  const b = second.createUniformPageAllocator({alignment: 256, maxBytes: 4096});
  a.addPages(Uint32Array.of(1024)); b.addPages(Uint32Array.of(1024));
  assert.deepEqual(a.allocate(16), {pageIndex: 0, offset: 0}); first.dispose(); first.dispose(); a.dispose();
  assert.throws(() => a.allocate(16), /RUST_CORE_DISPOSED/);
  assert.deepEqual(b.allocate(16), {pageIndex: 0, offset: 0});
  assert.deepEqual(b.allocate(16), {pageIndex: 0, offset: 256}); second.dispose();
  assert.equal(first.getTelemetry().liveAllocators, 0); assert.equal(second.getTelemetry().liveAllocators, 0);
});

test('older runtime packages reuse scalar fixed allocation plans when the run ABI is absent', async t => {
  const wasm = hostRuntime();
  Object.defineProperty(wasm.WasmUniformPageAllocator.prototype, 'allocate_run', {value: undefined});
  const f = fixture(t, 'fixed', async () => wasm);
  await f.renderer.init();
  f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  const first = f.renderer.info.f3d.rustCore;
  f.tint.setRGB(...colors[1]); f.renderer.render(f.scene, f.camera); await drain(f.renderer);
  const second = f.renderer.info.f3d.rustCore;
  assert.equal(second.runReservations, 0);
  assert.equal(second.allocations, 4);
  assert.equal(second.wasmCalls, first.wasmCalls, 'scalar runtime results are reusable without the run ABI');
  assert.equal(second.planReuses - first.planReuses, 2);
  assert.deepEqual(fixedPackets(f.device).map(packet => packet.color), [colors[0], colors[0], colors[1], colors[1]]);
  f.renderer.dispose(); assert.equal(f.renderer.info.f3d.rustCore.liveAllocators, 0);
});
