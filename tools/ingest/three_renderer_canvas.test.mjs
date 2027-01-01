/** Source Inspector Viewer contracts on real r186 CanvasTargets and QuadMeshes.
 * Recorded GPU commands prove destination, FIFO and resource ownership; they
 * do not execute WGSL or claim pixel/performance equivalence. */
import assert from 'node:assert/strict';
import test from 'node:test';
import * as T from '../../upstream/three.js/build/three.webgpu.js';
import {DisplayP3ColorSpace, LinearDisplayP3ColorSpace, LinearRec2020ColorSpace, ExtendedSRGBColorSpace,
  DisplayP3ColorSpaceImpl, LinearDisplayP3ColorSpaceImpl, LinearRec2020ColorSpaceImpl, ExtendedSRGBColorSpaceImpl} from '../../upstream/three.js/examples/jsm/math/ColorSpaces.js';
import {createWebGPURendererClass} from './three_renderer.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';

const Renderer = createWebGPURendererClass(T), N = T.TSL;
function fixture(t, options = {}) {
  const device = geometryDevice(), events = [];
  Object.assign(device.limits, {maxTextureDimension2D: 8192, maxBindingsPerBindGroup: 1000});
  device.createTexture = desc => {
    const texture = {dimension: '2d', depthOrArrayLayers: 1, sampleCount: 1, ...desc,
      width: desc.size.width ?? desc.size[0], height: desc.size.height ?? desc.size[1],
      createView(options = {}) { return {texture, ...options}; }, destroy() { this.destroyed = true; }};
    return texture;
  };
  device.createRenderPipeline = desc => ({...desc, getBindGroupLayout: () => ({})});
  device.createSampler = desc => ({...desc}); device.queue.writeTexture = () => {};
  const createEncoder = device.createCommandEncoder;
  device.createCommandEncoder = desc => {
    const encoder = createEncoder(), copies = [];
    return {...encoder,
      beginRenderPass(descriptor) {
        const pass = encoder.beginRenderPass(descriptor), recorded = device.passes.at(-1);
        return {...pass, setViewport(...values) { recorded.viewport = values; pass.setViewport(...values); },
          setScissorRect(...values) { recorded.scissor = values; pass.setScissorRect(...values); }};
      },
      copyTextureToTexture(source, destination, size) {
        const copy = {copy: true, source, destination, size, draws: []};
        copies.push(copy); events.push(copy);
      }, finish() { return [...encoder.finish(), ...copies]; }};
  };
  function canvas(name, width = 64, height = 48) {
    let configured;
    const counts = {configure: 0, unconfigure: 0, acquire: 0};
    const result = {name, width, height, style: {}, getContext: () => context};
    const context = {
      configure(value) { configured = value; counts.configure++; },
      unconfigure() { counts.unconfigure++; events.push({unconfigure: name}); },
      getCurrentTexture() {
        counts.acquire++; events.push({acquire: name});
        return Object.assign(device.createTexture({size: [result.width, result.height],
          format: configured.format, usage: configured.usage}), {canvasName: name, presentation: true});
      },
    };
    return {canvas: result, counts, get configuration() { return configured; }};
  }
  const main = canvas('main'), preview = canvas('preview', 32, 24);
  const renderer = new Renderer({canvas: main.canvas, device, ...options});
  renderer.outputColorSpace = T.LinearSRGBColorSpace;
  t.after(() => renderer.dispose());
  const mainTarget = renderer.getCanvasTarget(), previewTarget = new T.CanvasTarget(preview.canvas);
  const material = new T.NodeMaterial(); material.fragmentNode = N.vec4(N.screenUV, .75, 1);
  const quad = new T.QuadMesh(material);
  t.after(() => material.dispose());
  return {renderer, device, events, main, preview, mainTarget, previewTarget, quad};
}
const presented = device => device.passes.filter(pass => pass.desc.colorAttachments[0]?.view?.texture?.canvasName);
const drain = async renderer => { while (renderer._drain) await renderer._drain; };
// r186 disables canvas MSAA for a QuadMesh root. Exercise the ordinary
// multisampled path with identical geometry and material on a Mesh.
function ordinaryCanvasDraw({renderer, quad}) {
  const mesh = new T.Mesh(quad.geometry, quad.material);
  mesh.frustumCulled = false;
  return () => renderer.render(mesh, quad.camera);
}
function registerOutputSpaces(t) {
  const entries = {[DisplayP3ColorSpace]: DisplayP3ColorSpaceImpl,
    [LinearDisplayP3ColorSpace]: LinearDisplayP3ColorSpaceImpl, [LinearRec2020ColorSpace]: LinearRec2020ColorSpaceImpl,
    [ExtendedSRGBColorSpace]: ExtendedSRGBColorSpaceImpl};
  const old = new Map(Object.keys(entries).map(key => [key, T.ColorManagement.spaces[key]]));
  const enabled = T.ColorManagement.enabled, working = T.ColorManagement.workingColorSpace;
  T.ColorManagement.define(entries);
  t.after(() => {
    for (const [key, value] of old) {
      if (value === undefined) delete T.ColorManagement.spaces[key]; else T.ColorManagement.spaces[key] = value;
    }
    T.ColorManagement.enabled = enabled; T.ColorManagement.workingColorSpace = working;
  });
}
// Direct canvas and offscreen draws can share a pipeline. Select the
// destination recorded at submission, independently of pipeline reuse.
const outputDraws = device => device.snapshots.flat().filter(draw => draw.presentation);
function sampledSource(draw) {
  const textures = [...draw.groups.values()].flatMap(({group}) => group.entries)
    .map(entry => entry.resource?.texture).filter(Boolean);
  assert.equal(textures.length, 1, 'the source output graph samples exactly one working image');
  return textures[0];
}
// Reflect the pinned WGSL declaration rather than assuming an exposure buffer
// binding or offset. Dynamic offsets also belong to the accepted GPU draw.
function uniformValue(draw, code, owner, field, count = 1) {
  const declaration = new RegExp(`@binding\\(\\s*(\\d+)\\s*\\)\\s*@group\\(\\s*(\\d+)\\s*\\)\\s*var<uniform> ${owner}\\s*:\\s*(\\w+)`).exec(code);
  assert.ok(declaration, `source uniform block ${owner} is declared`);
  const [, binding, groupIndex, type] = declaration;
  const structure = new RegExp(`struct ${type}\\s*\\{([^}]*)\\}`).exec(code);
  assert.ok(structure);
  const layouts = {'f32': [4, 4], 'vec2<f32>': [8, 8], 'vec3<f32>': [16, 12],
    'vec4<f32>': [16, 16], 'mat3x3<f32>': [16, 48], 'mat4x4<f32>': [16, 64]};
  let offset = 0, found = false;
  for (const declaration of structure[1].split(',').map(value => value.trim()).filter(Boolean)) {
    const [name, memberType] = declaration.split(/\s*:\s*/);
    assert.ok(layouts[memberType], `known source uniform type ${memberType}`);
    const [alignment, size] = layouts[memberType];
    offset = Math.ceil(offset / alignment) * alignment;
    if (name === field) { assert.equal(size, count * 4); found = true; break; }
    offset += size;
  }
  assert.ok(found, `source uniform field ${owner}.${field} is declared`);
  const {group, offsets} = draw.groups.get(Number(groupIndex));
  const resource = group.entries.find(entry => entry.binding === Number(binding)).resource;
  const dynamic = group.layout.entries.filter(entry => entry.buffer?.hasDynamicOffset)
    .sort((a, b) => a.binding - b.binding).findIndex(entry => entry.binding === Number(binding));
  assert.ok(dynamic >= 0); assert.ok(offset + count * 4 <= resource.size);
  const bytes = draw.contents.get(resource.buffer), data = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const values = Array.from({length: count}, (_, i) => data.getFloat32((resource.offset ?? 0) + offsets[dynamic] + offset + i * 4, true));
  return count === 1 ? values[0] : values;
}
function outputPacket(draw) {
  const code = draw.pipeline.fragment.module.code;
  assert.match(code, /^\/\/ Three\.js r186 - Node System/);
  const main = code.slice(code.indexOf('@fragment'));
  const conversion = /mat3x3<f32>\(\s*([^)]*)\)/.exec(main);
  const matrix = conversion ? conversion[1].split(',').map(value => Math.fround(Number(value.trim()))) : null;
  if (matrix) { assert.equal(matrix.length, 9); assert.ok(matrix.every(Number.isFinite)); }
  const exposure = /reinhardToneMapping\(\s*\w+\.xyz,\s*(\w+)\.(\w+)\s*\)/.exec(main);
  const resolution = /fragCoord\.xy\s*\/\s*(\w+)\.(\w+)/.exec(main);
  assert.ok(resolution, 'the source output graph samples screenUV at the accepted output size');
  return {code, matrix, exposure: exposure ? uniformValue(draw, code, exposure[1], exposure[2]) : null,
    resolution: uniformValue(draw, code, resolution[1], resolution[2], 2),
    transfer: /sRGBTransferOETF\(/.test(main)};
}
function assertSourceAlpha(code) {
  assert.match(code, /color\.xyz \/ vec3<f32>\( color\.w \)/, 'source output unpremultiplies before conversion');
  assert.match(code, /clamp\( \w+\.w, 0\.0, 1\.0 \)/, 'source output clamps alpha independently of signed RGB');
  assert.match(code, /color\.xyz \* vec3<f32>\( color\.w \)/, 'source output premultiplies after conversion');
}

for (const [space, matrix, transfer] of [[DisplayP3ColorSpace, true, true],
  [LinearDisplayP3ColorSpace, true, false], [ExtendedSRGBColorSpace, false, true]])
test(`registered ${space} output retains the source conversion and default canvas color space`, async t => {
  registerOutputSpaces(t);
  const f = fixture(t, {alpha: true}), r = f.renderer; r.outputColorSpace = space;
  await r.init(); f.quad.render(r); await r.waitForGPU();
  const output = outputDraws(f.device); assert.equal(output.length, 1);
  const packet = outputPacket(output[0]);
  assert.equal(packet.transfer, transfer); assertSourceAlpha(packet.code);
  assert.deepEqual(packet.matrix, matrix ? T.ColorManagement._getMatrix(new T.Matrix3(), T.LinearSRGBColorSpace, space).elements.map(Math.fround) : null);
  assert.equal(output[0].pipeline.fragment.targets[0].format, 'bgra8unorm');
  assert.equal(f.main.configuration.colorSpace, 'srgb', 'r186 leaves native canvas interpretation at its sRGB default');
  assert.deepEqual(f.main.configuration.viewFormats, []);
  assert.equal(r._nodeCaptureBytes, 0);
});

test('queued registered output changes retain matrices, transfers and exposure without replaying callbacks', async t => {
  registerOutputSpaces(t);
  const f = fixture(t), r = f.renderer; r.outputColorSpace = DisplayP3ColorSpace;
  let updates = 0; f.quad.material.fragmentNode = N.vec4(N.uniform(.25).onRenderUpdate(() => { updates++; return .25; }), .5, .75, 1);
  r.toneMapping = T.ReinhardToneMapping; await r.init();
  const spaces = [DisplayP3ColorSpace, LinearDisplayP3ColorSpace, ExtendedSRGBColorSpace, T.SRGBColorSpace];
  for (const [index, space] of spaces.entries()) {
    r.outputColorSpace = space; r.toneMappingExposure = index + .5; f.quad.render(r);
  }
  r.outputColorSpace = T.LinearSRGBColorSpace; r.toneMappingExposure = 10;
  await r.waitForGPU();
  const packets = outputDraws(f.device).map(outputPacket);
  assert.equal(updates, 4); assert.equal(packets.length, 4);
  assert.deepEqual(packets.map(value => value.transfer), [true, false, true, true]);
  assert.deepEqual(packets.map(value => value.matrix !== null), [true, true, false, false]);
  assert.deepEqual(packets.map(value => value.exposure), [.5, 1.5, 2.5, 3.5]);
  assert.deepEqual(packets[0].matrix, packets[1].matrix);
  assert.equal(f.main.counts.configure, 1, 'conversion changes retain the original canvas owner');
  assert.equal(r.outputColorSpace, T.LinearSRGBColorSpace); assert.equal(r.toneMappingExposure, 10);
});

test('output conversion changes preserve loaded linear color, depth and stencil history', async t => {
  registerOutputSpaces(t);
  const f = fixture(t, {stencil: true}), r = f.renderer;
  r.outputColorSpace = DisplayP3ColorSpace; await r.init();
  f.quad.render(r); await r.waitForGPU();
  const scenePass = () => f.device.passes.filter(pass => pass.draws.length && !pass.desc.colorAttachments[0].view.texture.canvasName);
  const first = scenePass()[0], color = first.desc.colorAttachments[0].view.texture,
    depth = first.desc.depthStencilAttachment.view.texture;
  r.autoClear = false;
  for (const space of [LinearDisplayP3ColorSpace, T.SRGBColorSpace, ExtendedSRGBColorSpace, DisplayP3ColorSpace]) {
    r.outputColorSpace = space; f.quad.render(r);
  }
  await r.waitForGPU();
  const later = scenePass().slice(1); assert.equal(later.length, 4);
  for (const pass of later) {
    assert.equal(pass.desc.colorAttachments[0].view.texture, color);
    assert.equal(pass.desc.depthStencilAttachment.view.texture, depth);
    assert.equal(pass.desc.colorAttachments[0].loadOp, 'load');
    assert.equal(pass.desc.depthStencilAttachment.depthLoadOp, 'load');
    assert.equal(pass.desc.depthStencilAttachment.stencilLoadOp, 'load');
  }
  assert.equal(color.destroyed, undefined); assert.equal(depth.destroyed, undefined);
  assert.equal(f.main.counts.configure, 1); assert.equal(f.main.counts.unconfigure, 0);
});

test('registered clears and framebuffer copies keep linear storage across later output changes', async t => {
  registerOutputSpaces(t);
  const f = fixture(t), r = f.renderer, image = new T.FramebufferTexture(8, 8);
  t.after(() => image.dispose()); r.outputColorSpace = LinearDisplayP3ColorSpace;
  await r.init(); r.setClearColor(new T.Color(-.25, 2, .5)); r.clear(); r.copyFramebufferToTexture(image);
  r.outputColorSpace = DisplayP3ColorSpace; f.quad.render(r); r.outputColorSpace = T.SRGBColorSpace;
  await r.waitForGPU();
  const output = outputDraws(f.device); assert.equal(output.length, 2);
  const source = sampledSource(output[0]);
  const copy = f.events.find(event => event.copy); assert.equal(copy.source.texture, source);
  assert.equal(source.format, 'rgba16float'); assert.equal(source.canvasName, undefined);
  const clear = f.device.passes.find(pass => pass.desc.colorAttachments[0].view.texture === source);
  assert.deepEqual(clear.desc.colorAttachments[0].clearValue, {r: -.25, g: 2, b: .5, a: 1});
  assert.deepEqual(output.map(draw => outputPacket(draw).transfer), [false, true]);
  assert.equal(f.main.counts.acquire, 2, 'copying linear history does not acquire another presentation texture');
  assert.equal(f.main.counts.configure, 1);
});

test('color management changes retain the pinned output graph until its transform key changes', async t => {
  registerOutputSpaces(t);
  const f = fixture(t), r = f.renderer; r.outputColorSpace = DisplayP3ColorSpace;
  T.ColorManagement.enabled = false; await r.init(); f.quad.render(r);
  T.ColorManagement.enabled = true; f.quad.render(r);
  // r186 NodeManager.getOutputCacheKey includes toneMapping/currentColorSpace,
  // not ColorManagement.enabled. A changed output transform builds a new graph.
  r.toneMapping = T.ReinhardToneMapping; f.quad.render(r); await r.waitForGPU();
  const output = outputDraws(f.device), packets = output.map(outputPacket); assert.equal(packets.length, 3);
  assert.equal(output[0].pipeline, output[1].pipeline);
  assert.deepEqual(packets.map(packet => packet.transfer), [false, false, true]);
  assert.deepEqual(packets.map(packet => packet.matrix !== null), [false, false, true]);
  assert.deepEqual(packets[2].matrix, T.ColorManagement._getMatrix(new T.Matrix3(),
    T.LinearSRGBColorSpace, DisplayP3ColorSpace).elements.map(Math.fround));
  assert.equal(f.main.counts.configure, 1);
});

test('registered transforms remain independent for queued Inspector canvases and subsequent reuse', async t => {
  registerOutputSpaces(t);
  const f = fixture(t), r = f.renderer; r.outputColorSpace = DisplayP3ColorSpace;
  await r.init(); f.quad.render(r);
  r.setCanvasTarget(f.previewTarget); r.outputColorSpace = LinearDisplayP3ColorSpace; f.quad.render(r);
  r.setCanvasTarget(f.mainTarget); r.outputColorSpace = DisplayP3ColorSpace; f.quad.render(r);
  await r.waitForGPU();
  assert.deepEqual(presented(f.device).filter(pass => pass.draws.length).map(pass => pass.desc.colorAttachments[0].view.texture.canvasName), ['main', 'preview', 'main']);
  assert.deepEqual(outputDraws(f.device).map(draw => outputPacket(draw).transfer), [true, false, true]);
  assert.deepEqual(outputDraws(f.device).map(draw => outputPacket(draw).resolution), [[64, 48], [32, 24], [64, 48]]);
  assert.equal(f.main.counts.configure, 1); assert.equal(f.preview.counts.configure, 1);
  assert.equal(r.getCanvasTarget(), f.mainTarget);
  const session = r._session, source = r._frameBufferTargets.get(f.mainTarget), pipelines = f.device.pipelines.length;
  f.quad.render(r);
  assert.equal(r._drain, null, 'prepared scene and output input variants submit without another preparation');
  await r.waitForGPU();
  assert.equal(r._session, session, 'returning to a prepared profile keeps its canvas session');
  assert.equal(r._frameBufferTargets.get(f.mainTarget), source);
  assert.equal(f.device.pipelines.length, pipelines, 'a prepared output graph retains its pipelines');
  assert.equal(f.main.counts.configure, 1); assert.equal(f.preview.counts.configure, 1);
});

for (const [working, output, matrix, transfer] of [
  [LinearDisplayP3ColorSpace, T.SRGBColorSpace, true, true],
  [LinearDisplayP3ColorSpace, T.LinearSRGBColorSpace, true, false],
  [LinearDisplayP3ColorSpace, DisplayP3ColorSpace, false, true],
  [LinearRec2020ColorSpace, DisplayP3ColorSpace, true, true],
]) test(`native ${working} working color reaches ${output} through the source output graph`, async t => {
  registerOutputSpaces(t); T.ColorManagement.workingColorSpace = working;
  const f = fixture(t, {alpha: true, antialias: true}), r = f.renderer; r.outputColorSpace = output;
  r.toneMapping = T.ReinhardToneMapping; r.toneMappingExposure = 1.25;
  r.setClearColor(new T.Color(-.25, 2, .5), .5);
  await r.init(); f.quad.render(r); await r.waitForGPU();
  const draws = outputDraws(f.device); assert.equal(draws.length, 1);
  const packet = outputPacket(draws[0]); assertSourceAlpha(packet.code);
  const expectedMatrix = matrix ? T.ColorManagement._getMatrix(new T.Matrix3(), working, output).elements.map(Math.fround) : null;
  assert.deepEqual(packet.matrix, expectedMatrix); assert.equal(packet.transfer, transfer); assert.equal(packet.exposure, 1.25);
  const internal = r._frameBufferTargets.get(f.mainTarget);
  assert.equal(internal.texture.colorSpace, working); assert.equal(internal.samples, 4);
  const scenePass = f.device.passes.find(pass => pass.draws.length && !pass.desc.colorAttachments[0].view.texture.canvasName);
  assert.deepEqual(scenePass.desc.colorAttachments[0].clearValue, {r: -.125, g: 1, b: .25, a: .5});
  assert.equal(draws[0].pipeline.fragment.targets[0].format, 'bgra8unorm');
  assert.equal(draws[0].pipeline.multisample.count, 1);
  assert.equal(f.main.configuration.colorSpace, 'srgb'); assert.deepEqual(f.main.configuration.viewFormats, []);
  assert.equal(r._hdr, false); assert.equal(r._nodeCaptureBytes, 0);
});

for (const antialias of [false, true])
test(`native matching P3 working output keeps direct ${antialias ? 4 : 1}-sample canvas draws and clears`, async t => {
  registerOutputSpaces(t); T.ColorManagement.workingColorSpace = LinearDisplayP3ColorSpace;
  const f = fixture(t, {antialias, outputType: T.HalfFloatType}), r = f.renderer;
  r.outputColorSpace = LinearDisplayP3ColorSpace;
  assert.equal(r.currentColorSpace, LinearDisplayP3ColorSpace); assert.equal(r.needsFrameBufferTarget, false);
  r.setClearColor(new T.Color(-.25, 2, .5));
  const draw = ordinaryCanvasDraw(f);
  await r.init(); draw(); await assert.doesNotReject(r.waitForGPU(), 'direct P3 canvas rendering');
  const draws = f.device.snapshots.flat(); assert.equal(draws.length, 1);
  assert.doesNotMatch(draws[0].pipeline.fragment.module.code, /sRGBTransferOETF|sRGBTransferEOTF/);
  assert.equal(draws[0].pipeline.multisample.count, antialias ? 4 : 1);
  assert.equal(r._frameBufferTargets?.size ?? 0, 0); assert.equal(r._hdr, false);
  const pass = f.device.passes.find(value => value.draws.length);
  assert.deepEqual(pass.desc.colorAttachments[0].clearValue, {r: -.25, g: 2, b: .5, a: 1});
  r.setClearColor(new T.Color(2, -.5, .25)); r.clear(); await assert.doesNotReject(r.waitForGPU(), 'direct P3 canvas clearing');
  assert.deepEqual(f.device.passes.at(-1).desc.colorAttachments[0].clearValue, {r: 2, g: -.5, b: .25, a: 1});
  assert.equal(f.device.snapshots.flat().length, 1, 'matching working/output spaces need no conversion draw');
  assert.equal(r._frameBufferTargets?.size ?? 0, 0); assert.equal(r._nodeCaptureBytes, 0);
  f.quad.render(r); await r.waitForGPU();
  assert.equal(f.device.passes.at(-1).desc.colorAttachments[0].view.texture.sampleCount, 1);
});

test('queued direct and converted P3 canvas requests retain their working-space selection', async t => {
  registerOutputSpaces(t); T.ColorManagement.workingColorSpace = LinearDisplayP3ColorSpace;
  const f = fixture(t, {outputType: T.HalfFloatType}), r = f.renderer;
  r.outputColorSpace = LinearDisplayP3ColorSpace; await r.init(); f.quad.render(r);
  const direct = r._pending[0]; assert.equal(direct.outputProfile.workingColorSpace, LinearDisplayP3ColorSpace);
  r.outputColorSpace = T.SRGBColorSpace; r.toneMapping = T.ReinhardToneMapping; r.toneMappingExposure = .75;
  f.quad.render(r);
  T.ColorManagement.workingColorSpace = T.LinearSRGBColorSpace;
  r.outputColorSpace = DisplayP3ColorSpace; r.toneMappingExposure = 1.5; f.quad.render(r);
  r.outputColorSpace = T.LinearSRGBColorSpace; r.toneMapping = T.NoToneMapping;
  await r.waitForGPU();
  const draws = outputDraws(f.device); assert.equal(draws.length, 3);
  assert.doesNotMatch(draws[0].pipeline.fragment.module.code, /sRGBTransferOETF|sRGBTransferEOTF/);
  const packets = draws.slice(1).map(outputPacket);
  assert.deepEqual(packets.map(packet => packet.matrix), [
    T.ColorManagement._getMatrix(new T.Matrix3(), LinearDisplayP3ColorSpace, T.SRGBColorSpace).elements.map(Math.fround),
    T.ColorManagement._getMatrix(new T.Matrix3(), T.LinearSRGBColorSpace, DisplayP3ColorSpace).elements.map(Math.fround),
  ]);
  assert.deepEqual(packets.map(packet => packet.exposure), [.75, 1.5]);
  assert.deepEqual(packets.map(packet => packet.transfer), [true, true]);
  assert.equal(sampledSource(draws[1]), sampledSource(draws[2]));
  assert.equal(r._frameBufferTargets.get(f.mainTarget).texture.colorSpace, LinearDisplayP3ColorSpace);
  assert.equal(T.ColorManagement.workingColorSpace, T.LinearSRGBColorSpace);
  assert.equal(r._nodeCaptureBytes, 0);
});

test('working-space edits retain the pinned output graph until its transform key changes', async t => {
  registerOutputSpaces(t); T.ColorManagement.workingColorSpace = LinearDisplayP3ColorSpace;
  const f = fixture(t), r = f.renderer; r.outputColorSpace = T.SRGBColorSpace;
  await r.init(); f.quad.render(r);
  T.ColorManagement.workingColorSpace = T.LinearSRGBColorSpace; f.quad.render(r);
  r.toneMapping = T.ReinhardToneMapping; f.quad.render(r);
  r.toneMapping = T.NoToneMapping; f.quad.render(r); await r.waitForGPU();
  const output = outputDraws(f.device), packets = output.map(outputPacket); assert.equal(packets.length, 4);
  assert.equal(output[0].pipeline, output[1].pipeline);
  assert.deepEqual(packets.slice(0, 2).map(packet => packet.matrix), Array(2).fill(
    T.ColorManagement._getMatrix(new T.Matrix3(), LinearDisplayP3ColorSpace, T.SRGBColorSpace).elements.map(Math.fround)));
  assert.equal(packets[2].matrix, null); assert.equal(packets[3].matrix, null);
  assert.deepEqual(packets.map(packet => packet.transfer), [true, true, true, true]);
  assert.equal(r._frameBufferTargets.get(f.mainTarget).texture.colorSpace, LinearDisplayP3ColorSpace);
  assert.equal(r._outputQuads.get(r._frameBufferTargets.get(f.mainTarget)).records.size, 1);
  assert.equal(f.main.counts.configure, 1); assert.equal(r._nodeCaptureBytes, 0);
});

for (const antialias of [false, true])
test(`matching sRGB working and output values use a plain ${antialias ? 4 : 1}-sample canvas without a second transfer`, async t => {
  registerOutputSpaces(t); T.ColorManagement.workingColorSpace = T.SRGBColorSpace;
  const f = fixture(t, {antialias}), r = f.renderer;
  r.outputColorSpace = T.SRGBColorSpace;
  r.setClearColor(new T.Color(.25, .5, .75));
  await r.init(); ordinaryCanvasDraw(f)(); await r.waitForGPU();
  assert.equal(r.needsFrameBufferTarget, false);
  const draws = f.device.snapshots.flat(); assert.equal(draws.length, 1);
  assert.equal(draws[0].pipeline.fragment.targets[0].format, 'bgra8unorm');
  assert.equal(draws[0].pipeline.multisample.count, antialias ? 4 : 1);
  assert.doesNotMatch(draws[0].pipeline.fragment.module.code, /sRGBTransferOETF|sRGBTransferEOTF/);
  assert.deepEqual(f.device.passes.find(pass => pass.draws.length).desc.colorAttachments[0].clearValue,
    {r: .25, g: .5, b: .75, a: 1});
  assert.equal(r._frameBufferTargets?.size ?? 0, 0);
});

test('tone mapping keeps the sRGB working tag on the floating-point source framebuffer', async t => {
  registerOutputSpaces(t); T.ColorManagement.workingColorSpace = T.SRGBColorSpace;
  const f = fixture(t, {antialias: true}), r = f.renderer;
  r.outputColorSpace = T.SRGBColorSpace; r.toneMapping = T.ReinhardToneMapping; r.toneMappingExposure = .75;
  await r.init(); f.quad.render(r); await r.waitForGPU();
  const target = r._frameBufferTargets.get(f.mainTarget);
  assert.equal(target.texture.colorSpace, T.SRGBColorSpace);
  assert.equal(target.texture.type, T.HalfFloatType);
  const [source, output] = f.device.snapshots.flat();
  assert.equal(source.pipeline.fragment.targets[0].format, 'rgba16float');
  const packet = outputPacket(output);
  assert.equal(packet.transfer, false); assert.equal(packet.exposure, .75);
});

test('unregistered output and unsupported working spaces fail before native canvas allocation', async t => {
  registerOutputSpaces(t);
  const missing = fixture(t); missing.renderer.outputColorSpace = 'not-registered';
  await assert.rejects(missing.renderer.init(), /not registered/); assert.equal(missing.main.counts.configure, 0);
  const unknownWorking = fixture(t); T.ColorManagement.workingColorSpace = 'not-registered';
  await assert.rejects(unknownWorking.renderer.init(), /working color space is not registered/);
  assert.equal(unknownWorking.main.counts.configure, 0);
  const encoded = fixture(t); T.ColorManagement.workingColorSpace = T.SRGBColorSpace;
  await assert.rejects(encoded.renderer.init(), /requires a linear working color space/);
  assert.equal(encoded.main.counts.configure, 0);
  const working = fixture(t); working.renderer.outputColorSpace = DisplayP3ColorSpace;
  T.ColorManagement.workingColorSpace = DisplayP3ColorSpace;
  await assert.rejects(working.renderer.init(), /requires a linear working color space/); assert.equal(working.main.counts.configure, 0);
});

for (const antialias of [false, true])
test(`half-float linear canvas keeps source output format and ${antialias ? 4 : 1}-sample attachments`, async t => {
  const f = fixture(t, {outputType: T.HalfFloatType, antialias}), r = f.renderer;
  const draw = ordinaryCanvasDraw(f);
  r.setClearColor(new T.Color(-.25, 2, 4));
  await r.init(); draw(); await r.waitForGPU();
  assert.equal(f.main.configuration.format, 'rgba16float');
  assert.deepEqual(f.main.configuration.toneMapping, {mode: 'extended'});
  assert.deepEqual(f.main.configuration.viewFormats, []);
  const pass = f.device.passes.find(pass => pass.draws.length);
  assert.equal(pass.desc.colorAttachments[0].view.texture.format, 'rgba16float');
  assert.equal(pass.desc.colorAttachments[0].view.texture.sampleCount, antialias ? 4 : 1);
  assert.deepEqual(pass.desc.colorAttachments[0].clearValue, {r: -.25, g: 2, b: 4, a: 1});
  assert.equal(pass.draws[0].pipeline.multisample.count, antialias ? 4 : 1);
  if (antialias) {
    assert.equal(pass.desc.colorAttachments[0].resolveTarget.texture.canvasName, 'main');
    assert.equal(pass.desc.colorAttachments[0].resolveTarget.texture.format, 'rgba16float');
  }
  r.autoClear = false; draw(); await r.waitForGPU();
  assert.equal(f.device.passes.at(-1).desc.colorAttachments[0].loadOp, 'load');
  f.quad.render(r); await r.waitForGPU();
  assert.equal(f.device.passes.at(-1).desc.colorAttachments[0].view.texture.sampleCount, 1);
  assert.equal(f.device.passes.at(-1).desc.colorAttachments[0].loadOp, 'load');
});

test('half-float output keeps queued color transfers and independent scene-buffer precision', async t => {
  const f = fixture(t, {outputType: T.HalfFloatType, outputBufferType: T.UnsignedByteType, antialias: true}), r = f.renderer;
  r.toneMapping = T.ReinhardToneMapping; r.outputColorSpace = T.SRGBColorSpace;
  await r.init(); f.quad.render(r);
  r.outputColorSpace = T.LinearSRGBColorSpace; f.quad.render(r);
  r.outputColorSpace = T.SRGBColorSpace; f.quad.render(r);
  await r.waitForGPU();
  const output = presented(f.device).filter(pass => pass.draws.length);
  assert.equal(output.length, 3);
  assert.ok(output.every(pass => pass.desc.colorAttachments[0].view.texture.format === 'rgba16float'));
  const packets = outputDraws(f.device).map(outputPacket);
  assert.deepEqual(packets.map(packet => packet.transfer), [true, false, true]);
  for (const [index, pass] of output.entries()) {
    const packet = packets[index]; assertSourceAlpha(packet.code);
    if (packet.transfer) {
      assert.match(packet.code, /pow\( color, vec3<f32>\( 0\.41666 \) \)/);
      for (const value of ['1.055', '0.055', '12.92', '0.0031308'])
        assert.ok(packet.code.includes(`vec3<f32>( ${value} )`), `source sRGB transfer retains ${value}`);
    } else assert.doesNotMatch(packet.code, /sRGBTransferOETF/);
    assert.doesNotMatch(packet.code, /sRGBTransferEOTF/);
    const source = sampledSource(pass.draws[0]);
    assert.equal(source.format, 'rgba8unorm', 'outputType does not replace outputBufferType');
    assert.equal(source.sampleCount, 1);
  }
  const scene = f.device.passes.filter(pass => pass.draws.length && !pass.desc.colorAttachments[0].view.texture.canvasName);
  assert.ok(scene.every(pass => pass.desc.colorAttachments[0].view.texture.sampleCount === 4));
  assert.equal(r._nodeCaptureBytes, 0);
});

test('direct half-float framebuffer snapshots keep native storage and source public type', async t => {
  const f = fixture(t, {outputType: T.HalfFloatType}), r = f.renderer;
  const image = new T.FramebufferTexture(8, 8); t.after(() => image.dispose());
  await r.init(); f.quad.render(r); r.copyFramebufferToTexture(image);
  await r.waitForGPU();
  assert.equal(image.type, T.UnsignedByteType);
  const copy = f.events.find(event => event.copy);
  assert.equal(copy.source.texture.format, 'rgba16float');
  assert.equal(copy.destination.texture.format, 'rgba16float');
  assert.equal(copy.source.texture.canvasName, 'main');
});

test('explicit byte output selects the pinned BGRA format; unsupported output types fail before configuration', async t => {
  const f = fixture(t, {outputType: T.UnsignedByteType}); await f.renderer.init();
  assert.equal(f.main.configuration.format, 'bgra8unorm');
  assert.deepEqual(f.main.configuration.toneMapping, {mode: 'standard'});
  const invalid = fixture(t, {outputType: T.FloatType});
  await assert.rejects(invalid.renderer.init(), {code: 'F3D_RENDERER_UNSUPPORTED'});
  assert.equal(invalid.main.counts.configure, 0);
});

test('source CanvasTarget owns public size, pixel ratio, viewport and scissor state', t => {
  const f = fixture(t), r = f.renderer;
  assert.ok(f.mainTarget instanceof T.CanvasTarget);
  f.mainTarget.setSize(40, 30); f.mainTarget.setPixelRatio(2);
  assert.deepEqual(r.getSize(new T.Vector2()).toArray(), [40, 30]);
  assert.deepEqual(r.getDrawingBufferSize(new T.Vector2()).toArray(), [80, 60]);
  f.previewTarget.setPixelRatio(1.5);
  f.previewTarget.setViewport(1, 2, 12, 10, .125, .875);
  f.previewTarget.setScissor(3, 4, 8, 6); f.previewTarget.setScissorTest(true);
  assert.equal(r.setCanvasTarget(f.previewTarget), undefined);
  assert.equal(r.domElement, f.preview.canvas);
  assert.deepEqual(r.getViewport(new T.Vector4()).toArray(), [1, 2, 12, 10]);
  assert.deepEqual(r.getScissor(new T.Vector4()).toArray(), [3, 4, 8, 6]);
  assert.equal(r.getScissorTest(), true); assert.equal(r.getPixelRatio(), 1.5);
  r.setSize(20, 16); r.setViewport(2, 3, 10, 8, .25, .75);
  assert.deepEqual(f.previewTarget.getSize(new T.Vector2()).toArray(), [20, 16]);
  assert.equal(f.previewTarget._viewport.minDepth, .25);
  assert.equal(f.previewTarget._viewport.maxDepth, .75);
  r.setCanvasTarget(f.mainTarget);
  assert.equal(r.domElement, f.main.canvas);
  assert.deepEqual(r.getDrawingBufferSize(new T.Vector2()).toArray(), [80, 60]);
  assert.throws(() => r.setCanvasTarget({domElement: f.preview.canvas}), {code: 'F3D_RENDERER_SOURCE'});
  assert.equal(r.getCanvasTarget(), f.mainTarget);
});

test('the selected native context is usable before a preview draw and leased through queued work', async t => {
  const f = fixture(t), r = f.renderer, b = r.backend;
  assert.equal(f.mainTarget.isDefaultCanvasTarget, true);
  assert.equal(b.getDomElement(), f.main.canvas);
  assert.throws(() => r.getContext(), TypeError);
  assert.equal(f.main.counts.configure, 0);
  await r.init();
  const main = r.getContext();
  assert.equal(main, b.context);
  assert.equal(main, f.main.canvas.getContext('webgpu'));
  r.setCanvasTarget(f.previewTarget);
  const preview = b.getContext();
  assert.equal(r.getContext(), preview);
  assert.notEqual(preview, main);
  assert.equal(b.getDomElement(), f.main.canvas);
  assert.equal(f.preview.configuration.device, f.device);
  assert.equal(f.preview.configuration.format, b.utils.getPreferredCanvasFormat());
  assert.equal(f.preview.configuration.usage, 16 | 1);
  assert.deepEqual(f.preview.counts, {configure: 1, unconfigure: 0, acquire: 0});
  assert.equal(preview.getCurrentTexture().canvasName, 'preview');
  // Reassigning an unchanged HTML canvas dimension discards its current texture.
  let resets = 0;
  for (const key of ['width', 'height']) {
    let value = f.preview.canvas[key];
    Object.defineProperty(f.preview.canvas, key, {get: () => value, set(n) { value = n; resets++; }});
  }
  f.quad.render(r);
  r.setCanvasTarget(f.mainTarget);
  assert.equal(r.getContext(), main);
  f.previewTarget.dispose();
  assert.equal(f.preview.counts.unconfigure, 0, 'the pending draw owns the preview');
  await r.waitForGPU();
  assert.equal(resets, 0);
  assert.deepEqual(f.preview.counts, {configure: 1, unconfigure: 1, acquire: 2});
  assert.equal(f.main.counts.unconfigure, 0);
});

test('a prepared canvas switch submits before the next application queue operation', async t => {
  const {renderer: r, mainTarget, previewTarget, main, preview, quad} = fixture(t);
  const marks = [];
  preview.canvas.setAttribute = (...args) => marks.push(args);
  await r.init();
  quad.render(r); r.setCanvasTarget(previewTarget); quad.render(r);
  await r.waitForGPU();
  assert.deepEqual(marks, [['data-engine', `three.js r${T.REVISION} webgpu`]]);
  assert.equal(r.getContext(), preview.canvas.getContext('webgpu'));
  for (const [target, output] of [[mainTarget, main], [previewTarget, preview]]) {
    const before = output.counts.acquire;
    r.setCanvasTarget(target);
    quad.render(r);
    assert.equal(output.counts.acquire, before + 1);
    assert.equal(r._drain, null);
    assert.equal(output.counts.configure, 1);
  }
  assert.equal(marks.length, 1);
});

test('a preview retired from its configure hook cannot publish a stale context', async t => {
  const {renderer: r, previewTarget, preview} = fixture(t);
  await r.init();
  r.setCanvasTarget(previewTarget);
  const context = preview.canvas.getContext('webgpu'), configure = context.configure;
  context.configure = options => { configure(options); previewTarget.dispose(); };
  assert.throws(() => r.getContext(), {code: 'GPU_CANVAS_DISPOSED'});
  assert.deepEqual(preview.counts, {configure: 1, unconfigure: 1, acquire: 0});
  context.configure = configure;
  assert.equal(r.getContext(), context);
  assert.equal(preview.counts.configure, 2);
});

test('context-only preview cannot be stolen or retired by a competing renderer', async t => {
  const f = fixture(t), other = fixture(t);
  await f.renderer.init(); await other.renderer.init();
  f.renderer.setCanvasTarget(f.previewTarget);
  other.renderer.setCanvasTarget(new T.CanvasTarget(f.preview.canvas));
  const context = f.renderer.getContext();
  assert.throws(() => other.renderer.getContext(), {code: 'GPU_CANVAS_OWNERSHIP'});
  await other.renderer.dispose();
  assert.equal(f.preview.counts.unconfigure, 0);
  assert.equal(f.renderer.getContext(), context);
  await f.renderer.dispose();
  assert.equal(f.preview.counts.unconfigure, 1);
});

test('renderer forwards native context, capability and scissor calls with their original receivers', async t => {
  const {renderer: r} = fixture(t), b = r.backend;
  assert.equal(b.coordinateSystem, T.WebGPUCoordinateSystem);
  assert.equal(b.capabilities.backend, b);
  b.capabilities.getMaxAnisotropy = function () { assert.equal(this, b.capabilities); return 7; };
  b.getContext = function () { assert.equal(this, b); return 23; };
  const seen = [];
  b.setScissorTest = function (flag) { assert.equal(this, b); seen.push([flag, r.getScissorTest()]); };
  assert.equal(r.getMaxAnisotropy(), 7); assert.equal(r.getContext(), 23);
  r.setScissorTest(true); r.setScissorTest(false);
  assert.deepEqual(seen, [[true, true], [false, false]]);
});

test('selected CanvasTarget maps viewport and scissor calls before queued native drawing', async t => {
  const {renderer: r, preview, mainTarget, device, quad} = fixture(t);
  class InsetTarget extends T.CanvasTarget {
    setViewport(x, ...rest) { super.setViewport(x + 1, ...rest); }
    getViewport(out) { return super.getViewport(out).setX(this._viewport.x - 1); }
    setScissor(x, ...rest) { super.setScissor(x + 2, ...rest); }
  }
  const inset = new InsetTarget(preview.canvas);
  await r.init(); r.setCanvasTarget(inset);
  r.setViewport(2, 1, 20, 16, .25, .75);
  r.setScissor(3, 4, 12, 8); r.setScissorTest(true);
  const box = {};
  assert.equal(r.getScissor(box), box);
  assert.deepEqual(box, {x: 5, y: 4, width: 12, height: 8});
  assert.deepEqual(r.getViewport(new T.Vector4()).toArray(), [2, 1, 20, 16]);
  quad.render(r); r.setCanvasTarget(mainTarget); await r.waitForGPU();
  const passes = presented(device);
  assert.equal(passes.length, 1, 'WebGPU clears the whole attachment before scissored drawing');
  assert.equal(passes[0].desc.colorAttachments[0].loadOp, 'clear');
  assert.equal(passes[0].desc.depthStencilAttachment.depthLoadOp, 'clear');
  assert.deepEqual(passes[0].viewport, [3, 1, 20, 16, .25, .75]);
  assert.deepEqual(passes[0].scissor, [5, 4, 12, 8]);
});

test('queued main/preview/main QuadMesh draws retain their canvas, size and raster state', async t => {
  const f = fixture(t), r = f.renderer;
  await r.init();
  r.setViewport(2, 3, 40, 30); f.quad.render(r);
  f.previewTarget.setSize(28, 18); f.previewTarget.setPixelRatio(2);
  f.previewTarget.setViewport(1, 2, 20, 10, .125, .875);
  f.previewTarget.setScissor(3, 4, 8, 6); f.previewTarget.setScissorTest(true);
  r.setCanvasTarget(f.previewTarget); f.quad.render(r);
  r.setCanvasTarget(f.mainTarget); f.quad.render(r);
  assert.equal(f.main.counts.acquire, 0); assert.equal(f.preview.counts.acquire, 0);
  await r.waitForGPU();
  const passes = presented(f.device);
  assert.deepEqual(passes.map(pass => pass.desc.colorAttachments[0].view.texture.canvasName), ['main', 'preview', 'main']);
  assert.deepEqual(f.events.filter(event => event.acquire).map(event => event.acquire), ['main', 'preview', 'main']);
  assert.deepEqual(passes.map(pass => [pass.desc.colorAttachments[0].view.texture.width,
    pass.desc.colorAttachments[0].view.texture.height]), [[64, 48], [56, 36], [64, 48]]);
  assert.deepEqual(passes[0].viewport, [2, 3, 40, 30, 0, 1]);
  assert.deepEqual(passes[1].viewport, [2, 4, 40, 20, .125, .875]);
  assert.deepEqual(passes[1].scissor, [6, 8, 16, 12]);
  assert.equal(r.getCanvasTarget(), f.mainTarget);
  assert.equal(f.main.counts.configure, 1); assert.equal(f.preview.counts.configure, 1);
  assert.equal(r.info.f3d.presentedRenders, 3);
});

test('Inspector Viewer state reset and restoration preserve independent output transforms', async t => {
  const f = fixture(t), r = f.renderer;
  r.outputColorSpace = T.SRGBColorSpace; r.toneMapping = T.ReinhardToneMapping;
  await r.init(); f.quad.render(r);
  const previous = r.getCanvasTarget(), state = T.RendererUtils.resetRendererState(r);
  try {
    r.toneMapping = T.NoToneMapping; r.outputColorSpace = T.LinearSRGBColorSpace;
    r.setCanvasTarget(f.previewTarget); f.quad.render(r);
  } finally {
    r.setCanvasTarget(previous); T.RendererUtils.restoreRendererState(r, state);
  }
  f.quad.render(r); await r.waitForGPU();
  assert.deepEqual(f.events.filter(event => event.acquire).map(event => event.acquire), ['main', 'preview', 'main']);
  assert.equal(r.getCanvasTarget(), f.mainTarget);
  assert.equal(r.toneMapping, T.ReinhardToneMapping); assert.equal(r.outputColorSpace, T.SRGBColorSpace);
  assert.equal(f.main.counts.configure, 1, 'preview output does not rebuild the main canvas');
  assert.equal(f.preview.counts.configure, 1);
  assert.equal(r.backend.hasTimestamp, true, 'WebGPUBackend exposes the Inspector API');
  assert.equal(r.hasFeature('timestamp-query'), false);
  assert.equal(r.info.render.timestamp, 0, 'canvas support does not invent GPU timing data');
});

test('backend.delete waits for accepted preview work then releases and recreates only that canvas', async t => {
  const f = fixture(t), r = f.renderer;
  await r.init();
  r.setCanvasTarget(f.previewTarget); f.quad.render(r);
  r.backend.delete(f.previewTarget);
  r.setCanvasTarget(f.mainTarget); f.quad.render(r);
  assert.equal(f.preview.counts.unconfigure, 0);
  await r.waitForGPU();
  assert.equal(f.preview.counts.acquire, 1); assert.equal(f.preview.counts.unconfigure, 1);
  assert.equal(f.main.counts.unconfigure, 0); assert.equal(r.getCanvasTarget(), f.mainTarget);
  assert.ok(f.events.findIndex(event => event.acquire === 'preview') <
    f.events.findIndex(event => event.unconfigure === 'preview'));
  // Viewer creates a fresh CanvasTarget around the same DOM canvas on resize.
  const replacement = new T.CanvasTarget(f.preview.canvas); replacement.setSize(18, 14);
  r.setCanvasTarget(replacement); f.quad.render(r);
  r.setCanvasTarget(f.mainTarget); await r.waitForGPU();
  assert.equal(f.preview.counts.configure, 2);
  const last = presented(f.device).at(-1).desc.colorAttachments[0].view.texture;
  assert.equal(last.canvasName, 'preview'); assert.equal(last.width, 18); assert.equal(last.height, 14);
  r.dispose(); assert.equal(f.main.counts.unconfigure, 1); assert.equal(f.preview.counts.unconfigure, 2);
});

test('renderer sizing dispatches the selected r186 CanvasTarget event after viewport and style updates', t => {
  const {renderer: r, preview, previewTarget, mainTarget} = fixture(t), events = [];
  r.setCanvasTarget(previewTarget);
  previewTarget.addEventListener('resize', event => {
    assert.equal(event.target, previewTarget);
    events.push([preview.canvas.width, preview.canvas.height, preview.canvas.style.width,
      r.getPixelRatio(), r.getViewport(new T.Vector4()).toArray()]);
    if (events.length === 1) r.setPixelRatio(2);
  });
  r.setSize(33, 17);
  r.setPixelRatio(2);
  r.setDrawingBufferSize(25, 13, 1.5);
  r.xr.isPresenting = true;
  r.setSize(90, 100);
  r.setDrawingBufferSize(91, 101, 3);
  assert.deepEqual(events, [[33, 17, '33px', 1, [0, 0, 33, 17]],
    [66, 34, '33px', 2, [0, 0, 33, 17]], [37, 19, '33px', 1.5, [0, 0, 25, 13]]]);
  assert.equal(r.getPixelRatio(), 1.5);
  r.xr.isPresenting = false;
  r.setCanvasTarget(mainTarget);
  const failure = new Error('resize listener stopped');
  mainTarget.addEventListener('resize', () => { throw failure; });
  assert.throws(() => r.setSize(64, 48), error => error === failure);
});

test('native resize selects attachments on the next draw without repeating DOM setters or deferring a ready pass', async t => {
  const {renderer: r, device, main, quad} = fixture(t, {antialias: true});
  const draw = ordinaryCanvasDraw({renderer: r, quad});
  await r.init(); draw(); await drain(r);
  const create = device.createTexture, images = [], setters = [];
  device.createTexture = descriptor => {
    if (descriptor.label?.startsWith('f3d-canvas-')) images.push(descriptor.size);
    return create(descriptor);
  };
  for (const key of ['width', 'height']) {
    let value = main.canvas[key];
    Object.defineProperty(main.canvas, key, {get() { return value; }, set(v) { setters.push([key, v]); value = v; }});
  }
  r.setSize(110, 80); r.setDrawingBufferSize(80, 60, 2);
  assert.deepEqual(images, []);
  const before = main.counts.acquire;
  draw();
  assert.equal(main.counts.acquire, before + 1);
  assert.deepEqual(images, [[160, 120], [160, 120]]);
  assert.deepEqual(setters, [['width', 110], ['height', 80], ['width', 160], ['height', 120]]);
});

test('alternating direct and converted canvas passes keep prepared programs and acquire fresh presentations', async t => {
  const {renderer: r, main, mainTarget, device, quad} = fixture(t, {antialias: true});
  const render = ordinaryCanvasDraw({renderer: r, quad});
  let pipelines = 0;
  const build = device.createRenderPipelineAsync;
  device.createRenderPipelineAsync = descriptor => { pipelines++; return build(descriptor); };
  const draw = async space => {
    r.outputColorSpace = space;
    render(); await drain(r);
    return r._dispatcher;
  };
  await r.init();
  const direct = await draw(T.LinearSRGBColorSpace), output = await draw(T.SRGBColorSpace);
  assert.notEqual(direct, output);
  let waits = 0;
  for (const dispatcher of [direct, output]) {
    const idle = dispatcher.whenIdle;
    dispatcher.whenIdle = fence => { waits++; return idle.call(dispatcher, fence); };
  }
  const prepared = pipelines;
  assert.ok(prepared > 0);
  for (let i = 0; i < 2; i++) {
    assert.ok(await draw(T.LinearSRGBColorSpace) === direct);
    assert.ok(await draw(T.SRGBColorSpace) === output);
  }
  assert.equal(waits, 0, 'choosing a prepared program does not wait for earlier submissions');
  await r.waitForGPU();
  assert.equal(waits, 2, 'the explicit wait covers both sample counts');
  assert.equal(pipelines, prepared);
  assert.deepEqual(main.counts, {configure: 1, unconfigure: 0, acquire: 6});
  const images = device.passes.map(pass => pass.desc.colorAttachments[0])
    .map(color => (color.resolveTarget ?? color.view).texture).filter(texture => texture.canvasName);
  assert.equal(new Set(images).size, 6);
  r.backend.delete(mainTarget);
  assert.equal(direct.disposed, true); assert.equal(output.disposed, true);
  assert.equal(main.counts.unconfigure, 1);
  assert.notEqual(await draw(T.LinearSRGBColorSpace), direct);
  assert.equal(main.counts.configure, 2);
});

test('retiring a failed parked dispatcher still releases the active program and canvas lease', async t => {
  const {renderer: r, main, mainTarget, quad} = fixture(t, {antialias: true});
  await r.init(); quad.render(r); await drain(r);
  const parked = r._dispatcher;
  r.outputColorSpace = T.SRGBColorSpace; quad.render(r); await drain(r);
  const active = r._dispatcher, dispose = parked.dispose, failure = new Error('program cleanup failed');
  parked.dispose = () => { parked.dispose = dispose; dispose(); throw failure; };
  assert.throws(() => r.backend.delete(mainTarget), error => error === failure);
  assert.equal(active.disposed, true);
  assert.equal(main.counts.unconfigure, 1);
  assert.equal(r._session, null);
});

test('a failing canvas unconfigure cannot strand the next preview on renderer disposal', async t => {
  const f = fixture(t), r = new Renderer({canvas: f.preview.canvas, device: f.device});
  await r.init();
  const first = r.getCanvasTarget(), context = r.getContext();
  const unconfigure = context.unconfigure, failure = new Error('canvas cleanup failed');
  context.unconfigure = () => { unconfigure(); throw failure; };
  r.setCanvasTarget(f.mainTarget);
  const later = r.getContext();
  r.setCanvasTarget(first);
  await assert.rejects(r.dispose(), error => error === failure);
  assert.equal(f.preview.counts.unconfigure, 1);
  assert.equal(f.main.counts.unconfigure, 1);
  await f.renderer.init();
  assert.equal(f.renderer.getContext(), later);
  assert.equal(f.main.counts.configure, 2);
});

test('retiring a replaced canvas honors a preview draw accepted by the first unconfigure hook', async t => {
  const {renderer: r, preview, mainTarget, quad} = fixture(t);
  await r.init();
  const first = r.getContext(), unconfigure = first.unconfigure;
  mainTarget.domElement = preview.canvas;
  r.getContext();
  first.unconfigure = () => { unconfigure(); quad.render(r); };
  r.backend.delete(mainTarget);
  assert.ok(r._drain);
  assert.equal(preview.counts.unconfigure, 0);
  await r.waitForGPU();
  assert.deepEqual(preview.counts, {configure: 1, acquire: 1, unconfigure: 1});
});

test('direct CanvasTarget resize updates native storage before its next frame', async t => {
  const f = fixture(t), r = f.renderer;
  await r.init(); r.setCanvasTarget(f.previewTarget); f.quad.render(r); await drain(r);
  f.previewTarget.setSize(15, 9); f.previewTarget.setPixelRatio(2);
  f.quad.render(r); r.setCanvasTarget(f.mainTarget); await r.waitForGPU();
  const pass = presented(f.device).at(-1), texture = pass.desc.colorAttachments[0].view.texture;
  assert.deepEqual([texture.width, texture.height], [30, 18]);
  assert.deepEqual(pass.viewport ?? [0, 0, texture.width, texture.height, 0, 1], [0, 0, 30, 18, 0, 1]);
  assert.equal(f.preview.counts.configure, 1); assert.equal(r.domElement, f.main.canvas);
});

test('a queued preview keeps its accepted extent and restores a later source resize without a following draw', async t => {
  const {renderer: r, device, mainTarget, previewTarget, preview, quad} = fixture(t);
  await r.init();
  r.setCanvasTarget(previewTarget);
  quad.render(r);
  assert.ok(r._drain);
  previewTarget.setSize(27, 19);
  r.setCanvasTarget(mainTarget);
  await r.waitForGPU();
  const texture = presented(device).at(-1).desc.colorAttachments[0].view.texture;
  assert.deepEqual([texture.width, texture.height], [32, 24]);
  assert.deepEqual([preview.canvas.width, preview.canvas.height], [27, 19]);
  assert.equal(r.getCanvasTarget(), mainTarget);
});

test('queued converted canvas resizes retain accepted images across a zero-width request', async t => {
  const f = fixture(t), r = f.renderer;
  r.outputColorSpace = T.SRGBColorSpace; r.toneMapping = T.ReinhardToneMapping;
  const submit = f.device.queue.submit;
  let submittedOutputs = 0;
  f.device.queue.submit = commands => {
    for (const passes of commands) for (const pass of passes) {
      if (!pass.desc?.colorAttachments[0].view.texture.canvasName) continue;
      for (const draw of pass.draws) {
        assert.notEqual(sampledSource(draw).destroyed, true, 'an accepted private image remains live through submission');
        submittedOutputs++;
      }
    }
    submit(commands);
  };
  await r.init(); f.quad.render(r);
  r.setSize(0, 24); f.quad.render(r);
  r.setSize(40, 30); f.quad.render(r);
  assert.equal(f.main.counts.acquire, 0);
  await r.waitForGPU();
  const output = presented(f.device).filter(pass => pass.draws.length);
  assert.equal(submittedOutputs, 2); assert.equal(f.main.counts.acquire, 2, 'the zero-width output never acquires a swapchain texture');
  assert.deepEqual(output.map(pass => {
    const image = pass.desc.colorAttachments[0].view.texture;
    return [image.width, image.height];
  }), [[64, 48], [40, 30]]);
  assert.deepEqual(output.map(pass => {
    const image = sampledSource(pass.draws[0]); return [image.width, image.height];
  }), [[64, 48], [40, 30]]);
  assert.deepEqual(outputDraws(f.device).map(draw => outputPacket(draw).resolution), [[64, 48], [40, 30]]);
  assert.deepEqual(r.getSize(new T.Vector2()).toArray(), [40, 30]);
  assert.deepEqual([f.main.canvas.width, f.main.canvas.height], [40, 30]);
  assert.equal(r._nodeCaptureBytes, 0); assert.equal(r._pending.length, 0);
});

test('queued framebuffer copies retain each canvas producer after Viewer restores the main target', async t => {
  const f = fixture(t), r = f.renderer;
  await r.init();
  const mainImage = new T.FramebufferTexture(8, 8), previewImage = new T.FramebufferTexture(8, 8);
  t.after(() => { mainImage.dispose(); previewImage.dispose(); });
  f.quad.render(r); r.copyFramebufferToTexture(mainImage);
  r.setCanvasTarget(f.previewTarget); f.quad.render(r); r.copyFramebufferToTexture(previewImage);
  r.backend.delete(f.previewTarget); r.setCanvasTarget(f.mainTarget);
  await r.waitForGPU();
  const copies = f.events.filter(event => event.copy);
  assert.deepEqual(copies.map(copy => copy.source.texture.canvasName), ['main', 'preview']);
  assert.equal(f.preview.counts.unconfigure, 1);
  assert.equal(r.getCanvasTarget(), f.mainTarget);
});

test('failed preview preparation preserves the restored public canvas and releases its retired session', async t => {
  const f = fixture(t), r = f.renderer;
  await r.init();
  f.device.createRenderPipelineAsync = async () => { throw new Error('preview preparation rejected'); };
  r.setCanvasTarget(f.previewTarget); f.quad.render(r);
  r.backend.delete(f.previewTarget); r.setCanvasTarget(f.mainTarget);
  await assert.rejects(r.waitForGPU(), /preview preparation rejected/);
  assert.equal(r.getCanvasTarget(), f.mainTarget); assert.equal(r.domElement, f.main.canvas);
  assert.equal(f.preview.counts.acquire, 0); assert.equal(f.preview.counts.unconfigure, 1);
  assert.equal(f.main.counts.unconfigure, 0);
});

test('waitForGPU reports an already settled preparation failure after its canvas retires', async t => {
  const f = fixture(t), r = f.renderer, failure = new Error('retired preview preparation rejected');
  await r.init();
  f.device.createRenderPipelineAsync = async () => { throw failure; };
  r.setCanvasTarget(f.previewTarget); f.quad.render(r);
  r.backend.delete(f.previewTarget); r.setCanvasTarget(f.mainTarget);
  // A real application can wait in a later host turn, after the renderer's
  // fire-and-forget submission and all of its failed canvas state have drained.
  await assert.rejects(r._drain, error => error === failure);
  assert.equal(r._drain, null); assert.equal(f.preview.counts.unconfigure, 1);
  await assert.rejects(r.waitForGPU(), error => error === failure);
  assert.equal(r.getCanvasTarget(), f.mainTarget); assert.equal(r.domElement, f.main.canvas);
  assert.equal(f.main.counts.unconfigure, 0);
});

test('an immediate native depth copy propagates a synchronous allocation failure', async t => {
  const f = fixture(t), r = f.renderer, failure = new Error('target allocation rejected');
  const source = new T.RenderTarget(8, 8, {depthTexture: new T.DepthTexture(8, 8)});
  const destination = new T.RenderTarget(8, 8, {depthTexture: new T.DepthTexture(8, 8)});
  t.after(() => { source.dispose(); destination.dispose(); });
  await r.init();
  const createTexture = f.device.createTexture;
  f.device.createTexture = () => { throw failure; };
  assert.throws(() => r.copyTextureToTexture(source.depthTexture, destination.depthTexture), error => error === failure);
  f.device.createTexture = createTexture;
  assert.equal(r._pending.length, 0); assert.equal(r._transfers.pendingRequests, 0);
});

for (const alreadyWaiting of [false, true])
  test(`waitForGPU reports a failed source-void depth transfer (${alreadyWaiting ? 'active' : 'later'} wait)`, async t => {
    const f = fixture(t), r = f.renderer, failure = new Error('target allocation rejected');
    const source = new T.RenderTarget(8, 8, {depthTexture: new T.DepthTexture(8, 8)});
    const destination = new T.RenderTarget(8, 8, {depthTexture: new T.DepthTexture(8, 8)});
    t.after(() => { source.dispose(); destination.dispose(); });
    await r.init();
    // Occupy the queue with real preparation. An idle copy would allocate
    // synchronously and never exercise the deferred error owner.
    f.quad.render(r); assert.ok(r._drain);
    const waiting = alreadyWaiting ? r.waitForGPU() : null;
    const rejected = waiting ? assert.rejects(waiting, error => error === failure) : null;
    const createTexture = f.device.createTexture;
    f.device.createTexture = desc => {
      if ((desc.size.width ?? desc.size[0]) === 8) throw failure;
      return createTexture(desc);
    };
    assert.equal(r.copyTextureToTexture(source.depthTexture, destination.depthTexture), undefined, 'source method remains void');
    await drain(r);
    await new Promise(resolve => setImmediate(resolve));
    f.device.createTexture = createTexture;
    source.dispose(); destination.dispose();
    assert.equal(r._transfers.pendingRequests, 0);
    assert.equal(r._transfers.allocatedBytes, 0);
    assert.equal(r._targets.size, 0);
    if (rejected) await rejected;
    else await assert.rejects(r.waitForGPU(), error => error === failure);
    assert.equal(r._gpuWaiters, 0);
  });

for (const finish of ['completion', 'disposal'])
test(`independent target validation rejects GPU waits before canvas ${finish}`, async t => {
  const f = fixture(t), r = f.renderer, failure = new Error('independent target validation failed');
  const destination = new T.RenderTarget(2, 2);
  t.after(() => destination.dispose());
  await r.init(); f.quad.render(r); await r.waitForGPU();
  let finishFence, rejectValidation, releases = 0;
  const fence = new Promise(resolve => { finishFence = resolve; });
  const validation = new Promise((resolve, reject) => { rejectValidation = reject; });
  f.device.completion = fence;
  f.device.scopeError = validation;
  const upload = r.writeRenderTargetPixelsAsync(destination, new Uint8Array(16));
  const rejectedUpload = assert.rejects(upload, error => error === failure);
  f.device.scopeError = null;
  // These are the renderer's private PMREM/ping-pong release callbacks. A
  // rejected independent owner cannot retire images still used by the canvas.
  r._pmremIdleReleases = [() => { releases++; }];
  const outcomes = [{}, {}];
  const waits = outcomes.map(outcome => r.waitForGPU().then(
    () => { outcome.success = true; }, error => { outcome.error = error; }));
  try {
    await new Promise(resolve => setImmediate(resolve));
    assert.equal(r._transfers.pendingRequests, 1);
    rejectValidation(failure);
    await rejectedUpload;
    await new Promise(resolve => setImmediate(resolve));
    for (const outcome of outcomes)
      assert.equal(outcome.error, failure, 'the known target error must not wait for an unrelated canvas fence');
    assert.equal(releases, 0, 'submitted canvas resources stay retained after public rejection');
    assert.equal(r._gpuWaiters, 2, 'each failed caller still owns its outstanding drain');
    if (finish === 'disposal') await r.dispose();
    else finishFence();
    await Promise.all(waits);
    await new Promise(resolve => setImmediate(resolve));
    assert.equal(r._gpuWaiters, 0);
    assert.equal(releases, 1, 'shared private images retire once after both drains settle');
  } finally { finishFence(); }
});

test('successful GPU waits retain private images through independent target validation', async t => {
  const f = fixture(t), r = f.renderer, destination = new T.RenderTarget(2, 2);
  t.after(() => destination.dispose());
  await r.init(); f.quad.render(r); await r.waitForGPU();
  let validate, releases = 0, completed = false;
  const validation = new Promise(resolve => { validate = resolve; });
  f.device.scopeError = validation;
  const upload = r.writeRenderTargetPixelsAsync(destination, new Uint8Array(16));
  f.device.scopeError = null;
  r._pmremIdleReleases = [() => { releases++; }];
  const waiting = r.waitForGPU().then(() => { completed = true; });
  try {
    await new Promise(resolve => setImmediate(resolve));
    assert.equal(completed, false, 'a completed canvas fence does not validate independent target work');
    assert.equal(releases, 0);
    validate(null);
    await Promise.all([upload, waiting]);
    assert.equal(completed, true); assert.equal(releases, 1); assert.equal(r._gpuWaiters, 0);
  } finally { validate(null); }
});

test('accepted preview draws and framebuffer copies keep the captured canvas when domElement changes', async t => {
  const f = fixture(t), r = f.renderer, image = new T.FramebufferTexture(8, 8);
  t.after(() => image.dispose());
  await r.init();
  r.setCanvasTarget(f.previewTarget); f.quad.render(r); r.copyFramebufferToTexture(image);
  // Source identity is unchanged: only its mutable canvas property is replaced.
  f.previewTarget.domElement = f.main.canvas;
  r.setCanvasTarget(f.mainTarget); f.quad.render(r);
  r.backend.delete(f.previewTarget);
  await r.waitForGPU();
  assert.deepEqual(f.events.filter(event => event.acquire).map(event => event.acquire), ['preview', 'preview', 'main']);
  assert.deepEqual(presented(f.device).map(pass => pass.desc.colorAttachments[0].view.texture.canvasName), ['preview', 'main']);
  assert.equal(f.events.find(event => event.copy).source.texture.canvasName, 'preview');
  assert.equal(f.preview.counts.unconfigure, 1, 'delete retires the captured canvas after its draw and copy');
  assert.equal(f.main.counts.unconfigure, 0);
  assert.equal(r.getCanvasTarget(), f.mainTarget); assert.equal(r.domElement, f.main.canvas);
});

test('failed final destination or canvas retention releases captured resources transactionally', async t => {
  const f = fixture(t), r = f.renderer, target = new T.RenderTarget(8, 8);
  const texture = new T.DataTexture(new Uint8Array([64, 128, 192, 255]), 1, 1);
  texture.needsUpdate = true; f.quad.material.fragmentNode = N.texture(texture);
  const scene = new T.Scene(), fixed = new T.Mesh(new T.PlaneGeometry(), new T.MeshBasicMaterial());
  fixed.frustumCulled = false; scene.add(f.quad, fixed);
  t.after(() => { target.dispose(); texture.dispose(); fixed.geometry.dispose(); fixed.material.dispose(); });
  await r.init(); r.setRenderTarget(target);
  const capture = r._captureNodeFrame, retainTarget = r._targets.retainGeneration, retainCanvas = r._canvases.retain;
  let captured, targetLeases = 0;
  r._captureNodeFrame = function (request) { return captured = capture.call(this, request); };
  try {
    for (const stage of ['destination', 'canvas']) {
      const rejection = new Error(stage + ' retention rejected');
      r._targets.retainGeneration = entry => {
        assert.ok(r._nodeCaptureBytes > 0);
        assert.ok(captured.objects.has(f.quad)); assert.ok(captured.objects.has(fixed));
        assert.equal(r._materialCaptureValues, 0, 'native packets already own both materials');
        if (stage === 'destination') throw rejection;
        const release = retainTarget(entry); targetLeases++;
        return () => { targetLeases--; release(); };
      };
      r._canvases.retain = (...args) => {
        if (stage === 'canvas') throw rejection;
        return retainCanvas(...args);
      };
      assert.throws(() => r.render(scene, f.quad.camera), error => error === rejection);
      assert.ok(captured.textureUses.length > 0);
      assert.ok(captured.textureUses.every(lease => lease.released), 'sampled source leases are released');
      assert.equal(r._nodeCaptureBytes, 0); assert.equal(r._materialCaptureValues, 0);
      assert.equal(targetLeases, 0); assert.equal(r._pending.length, 0);
      assert.equal(f.device.submissions.length, 0);
    }
  } finally {
    r._captureNodeFrame = capture; r._targets.retainGeneration = retainTarget; r._canvases.retain = retainCanvas;
  }
});
