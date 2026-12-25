/** Actual HDR composition, offscreen/canvas owners and output shader submission.
 * Only native GPU calls and the borrowed source renderer are recorded. No WGSL
 * execution or Three.js source-scene fidelity is asserted by these host tests.
 */
import assert from 'node:assert/strict';
import test from 'node:test';
import {createGpuHdrCanvasRenderer} from './gpu_hdr_canvas.mjs';
import {createGpuTextureVisualPipeline} from './gpu_texture_visual_pipeline.mjs';
import {createGpuProbeGiEngine} from './gpu_probe_gi.mjs';
import {createGpuReflectionProbeSystem} from './gpu_reflection_probes.mjs';
import {createGpuSsgiBitmaskPass} from './gpu_xegtao.mjs';
import {createGpuAutoExposure} from './gpu_auto_exposure.mjs';
import {createGpuHillaireAtmosphere} from './gpu_atmosphere_froxel.mjs';
import {BILATERAL_HALF_TO_FULL_UPSAMPLE_WGSL} from './gpu_hiz_ssr.mjs';
import {ANIMATION_TONE_MAPPINGS} from './animation_output.mjs';
import {gpuPostprocessFixture, deferred} from './fixtures/animation/gpu_postprocess_fixture.mjs';

function fixture() {
  const f = gpuPostprocessFixture(), presented = [], sceneFrames = [], entry = deferred();
  const controls = {renderError: null, prepare: null, sceneFailed: false, acquire: null};
  let configuration, unconfigured = 0, sceneDisposed = 0, factoryOptions, factorySignal;
  const create = f.device.createTexture;
  f.device.createTexture = d => { const t = create(d); t.sampleCount = d.sampleCount ?? 1; return t; };
  const canvas = {width: 16, height: 8, getContext(kind) {
    assert.equal(kind, 'webgpu');
    return {
      configure(d) { configuration = d; },
      unconfigure() { unconfigured++; },
      getCurrentTexture() {
        const t = f.texture(canvas.width, canvas.height, configuration.format, configuration.usage);
        presented.push(t); return t;
      },
    };
  }};
  const source = {
    render(input, frame) {
      if (controls.renderError) throw controls.renderError;
      sceneFrames.push({input, frame});
      assert.equal(frame.colorView.texture.format, factoryOptions.format);
      assert.equal(frame.colorView.texture.destroyed, 0);
      const encoder = f.device.createCommandEncoder();
      const pass = encoder.beginRenderPass({colorAttachments: [{view: frame.colorView,
        resolveTarget: frame.resolveTarget, loadOp: 'clear', storeOp: 'store', clearValue: frame.clearColor}],
        ...(frame.depthView ? {depthStencilAttachment: {view: frame.depthView}} : {})});
      pass.end(); f.device.queue.submit([encoder.finish()]); return source;
    },
    get failed() { return controls.sceneFailed; },
    get disposed() { return sceneDisposed > 0; },
    get diagnostics() { return {sourceFrames: sceneFrames.length}; },
    whenIdle() { return Promise.resolve(); },
    prepare() { return controls.prepare?.promise; },
    dispose() { sceneDisposed++; },
  };
  const factory = (device, options, {signal}) => {
    assert.equal(device, f.device); factoryOptions = options; factorySignal = signal;
    entry.resolve(); return controls.acquire?.promise ?? source;
  };
  return {...f, canvas, source, factory, presented, sceneFrames, entry, sourceControls: controls,
    get factoryOptions() { return factoryOptions; }, get factorySignal() { return factorySignal; },
    get sceneDisposed() { return sceneDisposed; }, get unconfigured() { return unconfigured; }};
}
const make = (f, options = {}) => createGpuHdrCanvasRenderer(f.canvas, f.factory, {device: f.device, ...options});
const drained = f => {
  f.calls.textures.forEach(t => assert.equal(t.destroyed, 1));
  f.calls.buffers.forEach(b => assert.equal(b.destroyed, 1));
  f.presented.forEach(t => assert.equal(t.destroyed, 0));
  assert.equal(f.calls.deviceDestroyed, 0);
};
const parameters = f => f.calls.writes.map(w => {
  const d = new DataView(w.bytes.buffer);
  return [d.getFloat32(0, true), d.getUint32(4, true), d.getUint32(8, true), d.getUint32(12, true)];
});

for (const sampleCount of [1, 4]) test(`HDR scene -> ${sampleCount}x resolve -> output uses one current presentation texture`, async () => {
  const f = fixture(), r = await make(f, {renderTarget: {sampleCount, depthFormat: 'depth32float'}});
  assert.deepEqual(f.factoryOptions, {format: 'rgba16float', sampleCount, depthFormat: 'depth32float'});
  assert.deepEqual(r.rendererOptions, {format: 'bgra8unorm-srgb', sampleCount: 1, depthFormat: null});
  const camera = {}; assert.equal(r.render(camera), r);
  assert.equal(f.sceneFrames[0].input, camera);
  assert.equal(f.sceneFrames[0].frame.output, undefined);
  assert.deepEqual(f.sceneFrames[0].frame.clearColor, [0, 0, 0, 1]);
  assert.equal(f.calls.submissions.length, 2);
  const sourcePass = f.calls.submissions[0][0].passes[0], outputPass = f.calls.submissions[1][0].passes[0];
  const resolved = sourcePass.descriptor.colorAttachments[0].resolveTarget ?? sourcePass.descriptor.colorAttachments[0].view;
  assert.equal(outputPass.bindings.entries[0].resource.texture, resolved.texture);
  assert.equal(outputPass.descriptor.colorAttachments[0].view.texture, f.presented[0]);
  assert.equal(outputPass.pipeline.fragment.targets[0].format, 'bgra8unorm-srgb');
  assert.equal(outputPass.vertices, 3);
  assert.deepEqual(parameters(f), [[1, 4, 0, 2]]);
  const initialTextures = f.calls.textures.length, initialGroups = f.calls.groups.length;
  r.render(camera, {output: {toneMapping: 'reinhard', exposure: 2}});
  assert.equal(f.calls.textures.length, initialTextures);
  assert.equal(f.calls.groups.length, initialGroups);
  assert.equal(f.presented.length, 2); assert.notEqual(f.presented[0], f.presented[1]);
  assert.equal(r.diagnostics.renderer.outputSubmissions, 2);
  assert.equal(r.diagnostics.canvas.attachmentBytes, 0);
  await r.whenIdle(); r.dispose(); drained(f); assert.equal(f.sceneDisposed, 1);
});

function studioFixture() {
  const f = fixture();
  const {device} = f;
  let intermediateViews = 0;
  const texture = device.createTexture;
  device.createTexture = d => {
    const result = texture(d), view = result.createView;
    result.label = d.label;
    result.createView = descriptor => { intermediateViews++; return view(descriptor); };
    return result;
  };
  const encoder = device.createCommandEncoder;
  const compute = [];
  device.createCommandEncoder = () => {
    const e = encoder();
    e.beginComputePass = () => {
      let label;
      return {
        setPipeline(p) { label = p.label ?? p.compute.module.label; },
        setBindGroup() {}, dispatchWorkgroups() { compute.push([e, label, this]); }, end() {},
      };
    };
    return e;
  };
  const pipeline = async descriptor => ({...descriptor, getBindGroupLayout: () => ({})});
  device.createRenderPipelineAsync = device.createComputePipelineAsync = pipeline;
  device.createSampler = options => options;
  device.queue.writeTexture = () => {};
  return {f, compute, intermediateViews: () => intermediateViews};
}

test('texture setup releases finished effects and buffers when fused output compilation fails', async () => {
  const {f} = studioFixture(), failure = new Error('fused output rejected');
  const compile = f.device.createRenderPipelineAsync;
  f.device.createRenderPipelineAsync = async d => {
    if (d.label.startsWith('f3d-texvis-fused-')) throw failure;
    return compile(d);
  };
  let disposals = 0;
  await assert.rejects(createGpuTextureVisualPipeline(f.device, {
    ssgiPassBuilder: () => ({dispose() { disposals++; }}),
  }), error => error === failure);
  assert.equal(disposals, 1);
  drained(f);
});

test('texture setup releases a late effect even after another shader has failed', async () => {
  const {f} = studioFixture(), late = deferred(), failure = new Error('motion rejected');
  const compile = f.device.createComputePipelineAsync;
  f.device.createComputePipelineAsync = async d => {
    if (d.label === 'f3d-texvis-motion-merge') throw failure;
    return compile(d);
  };
  let disposals = 0;
  await assert.rejects(createGpuTextureVisualPipeline(f.device, {
    ssgiPassBuilder: () => late.promise,
  }), error => error === failure);
  late.resolve({dispose() { disposals++; }});
  await new Promise(setImmediate);
  assert.equal(disposals, 1);
  drained(f);
});

for (const mode of ['abort', 'lost', 'rejected']) test(`texture setup stops during fused compilation on ${mode}`, async () => {
  const {f} = studioFixture(), controller = new AbortController();
  const started = deferred(), pending = deferred(), failure = new Error('lost during output setup');
  const compile = f.device.createRenderPipelineAsync;
  f.device.createRenderPipelineAsync = d => {
    if (!d.label.startsWith('f3d-texvis-fused-')) return compile(d);
    started.resolve();
    return pending.promise;
  };
  const building = mode === 'abort'
    ? make(f, {visualPreset: 'studio', signal: controller.signal})
    : createGpuTextureVisualPipeline(f.device);
  await started.promise;
  const count = f.calls.buffers.length;
  if (mode === 'abort') controller.abort();
  else if (mode === 'lost') f.lost.resolve({message: failure.message});
  else f.lost.reject(failure);
  await assert.rejects(building, mode === 'abort' ? {code: 'GPU_CANVAS_ABORTED'}
    : mode === 'lost' ? /F3D_TEX_VISUAL_DEVICE_LOST: lost during output setup/ : e => e === failure);
  drained(f);
  pending.resolve({});
  await new Promise(setImmediate);
  assert.equal(f.calls.buffers.length, count);
  drained(f);
});

test('texture setup unwinds partially allocated buffers and loss disposes a ready pipeline once', async () => {
  const {f} = studioFixture(), allocate = f.device.createBuffer;
  f.device.createBuffer = d => {
    if (d.label === 'f3d-tv-dummy-ae') throw new Error('allocation stopped');
    return allocate(d);
  };
  await assert.rejects(createGpuTextureVisualPipeline(f.device), /allocation stopped/);
  drained(f);
  f.device.createBuffer = allocate;
  const owner = await createGpuTextureVisualPipeline(f.device);
  f.lost.resolve({message: 'device replaced'});
  await new Promise(setImmediate);
  assert.equal(owner.disposed, true);
  owner.dispose();
  drained(f);
});

for (const create of [createGpuProbeGiEngine, createGpuReflectionProbeSystem]) {
  test(`${create.name} leaves no fixed allocations on shader rejection or a late binding failure`, async () => {
    const {f} = studioFixture(), compile = f.device.createRenderPipelineAsync;
    f.device.createRenderPipelineAsync = async () => { throw new Error('capture shader failed'); };
    await assert.rejects(create(f.device), /capture shader failed/);
    assert.equal(f.calls.buffers.length + f.calls.textures.length, 0);
    f.device.createRenderPipelineAsync = compile;
    f.device.createBindGroup = () => { throw new Error('probe binding failed'); };
    await assert.rejects(create(f.device), /probe binding failed/);
    assert.ok(f.calls.buffers.length && f.calls.textures.length);
    drained(f);
  });
}

for (const [name, create, last] of [
  ['local exposure', device => createGpuAutoExposure(device, {localExposure: true}), 'f3d-auto-exposure-probe-read'],
  ['froxel atmosphere', device => createGpuHillaireAtmosphere(device, {enableFroxelFog: true}), 'u-froxel-integrate'],
]) test(`${name} releases textures and uniforms on late buffer failure`, async () => {
  const {f} = studioFixture(), allocate = f.device.createBuffer;
  f.device.createBuffer = d => {
    if (d.label.endsWith(last)) throw new Error('buffer unavailable');
    return allocate(d);
  };
  await assert.rejects(create(f.device), /buffer unavailable/);
  assert.ok(f.calls.textures.length && f.calls.buffers.length);
  drained(f);
});

for (const route of ['forward', 'texture']) test(`late ${route} effect compiles after cancellation issue no allocations, uploads or submits`, async () => {
  const {f} = studioFixture(), controller = new AbortController(), gate = deferred();
  const compile = f.device.createRenderPipelineAsync, started = deferred();
  const captures = [];
  f.device.createRenderPipelineAsync = f.device.createComputePipelineAsync = async d => {
    const label = d.label ?? d.compute?.module.label;
    if (label?.endsWith('/capture') || label === 'f3d-ssgi-temporal' ||
        label === 'f3d-auto-exposure-adapt' || label?.endsWith('/transmittance')) {
      captures.push(label);
      if (captures.length === (route === 'forward' ? 1 : 5)) started.resolve();
      await gate.promise;
    }
    return compile(d);
  };
  const building = route === 'forward'
    ? make(f, {signal: controller.signal, forwardExposure: true})
    : createGpuTextureVisualPipeline(f.device, {signal: controller.signal, enableAtmosphere: true});
  await started.promise;
  controller.abort();
  await assert.rejects(building, route === 'forward' ? {code: 'GPU_CANVAS_ABORTED'} : {name: 'AbortError'});
  drained(f);
  const counts = () => [f.calls.textures.length, f.calls.buffers.length, f.calls.writes.length, f.calls.submissions.length];
  const before = counts();
  gate.resolve();
  await new Promise(setImmediate);
  assert.deepEqual(counts(), before);
  drained(f);
});

test('wider object motion preserves the existing HDR resize capacity and explicit caps',async()=>{
  for(const capped of [false,true]){
    const {f}=studioFixture();
    Object.assign(f.device.limits,{maxColorAttachments:5,maxColorAttachmentBytesPerSample:40,maxTextureDimension2D:8192});
    // Core MRT with paired contacts and depth costs 36 B/pixel before widening.
    const [w,h]=capped?[32,16]:[4096,3456];
    const owner=await make(f,{visualPreset:'studio',renderTarget:capped?{maxBytes:(w*h+16*8)*36}:{}});
    try{
      owner.resize(w,h);
      owner.render(null);
      await owner.whenIdle();
      assert.equal(f.factoryOptions.colorFormats[3],capped?'rg16float':'rgba16float');
    }finally{owner.dispose();}
  }
});

test('HDR programs use the active raster and keep explicit viewports at native scale', async () => {
  const {f} = studioFixture();
  const owner = await make(f, {visualPreset: 'studio', renderScale: 0.5});
  const full = {viewportSize: [16, 8]};
  owner.render(null, full);
  assert.deepEqual(f.sceneFrames[0].frame.targetSize, [8, 4, 8, 4]);
  assert.equal(full.targetSize, undefined);
  owner.render(null, {viewport: [2, 1, 12, 6, 0, 1], viewportSize: [12, 6]});
  assert.deepEqual(f.sceneFrames[1].frame.targetSize, [16, 8, 12, 6]);
  await owner.whenIdle();
  owner.dispose();
});

test('studio reuses intermediate bindings and submits visual, bloom, exposure and output together', async () => {
  const {f, compute, intermediateViews} = studioFixture();
  const {calls} = f;
  const owner = await make(f, {visualPreset: 'studio'});
  const frame = () => {
    const before = calls.submissions.length;
    compute.length = 0;
    owner.render(null);
    // The borrowed scene submits separately before the whole post chain.
    assert.equal(calls.submissions.length - before, 2);
    const [{passes}] = calls.submissions.at(-1);
    const sharpened = passes.find(p => p.descriptor.label === 'f3d-texvis-fused-output').descriptor.colorAttachments[0].view.texture;
    assert.equal(sharpened.label, 'f3d-tv-comp-hdr');
    assert.equal(passes.at(-1).bindings.entries[0].resource.texture, sharpened);
    assert.ok(!calls.textures.some(t => t.label === 'F3D HDR visual quality output'));
    assert.ok(passes.some(p => p.descriptor.label === 'Animation bloom karis_extract_main'));
    assert.ok(!passes.some(p => p.descriptor.label === 'Animation bloom composite_main'));
    assert.equal(passes.at(-1).descriptor.colorAttachments[0].view.texture, f.presented.at(-1));
    assert.ok(compute.some(([, label]) => label === 'f3d-texvis-tsr-taa'));
    assert.ok(compute.some(([, label]) => label?.includes('exposure')));
    assert.equal(new Set(compute.map(([e]) => e)).size, 1);
  };
  for (let i = 0; i < 3; i++) frame(); // reset, history 1, history 0
  const counts = () => [calls.groups.length, intermediateViews(), calls.buffers.length];
  const warm = counts();
  frame(); frame();
  assert.deepEqual(counts(), warm);
  owner.resize(32, 16);
  frame();
  assert.ok(calls.groups.length > warm[0]);
  owner.dispose();
  drained(f);
});

test('forward draws preserve fog and background policy without assuming borrowed HDR is nonnegative', async () => {
  const {f} = studioFixture();
  f.device.features = new Set(['shader-f16']);
  const continuousLaw = {paintSkyBackdrop: false};
  f.source.bridge = {lastRenderMetadata: {hasNonGbufferDraws: true, fogFrame: {}, continuousLaw}};
  let inputs;
  const owner = await make(f, {visualPreset: 'studio', visualPipeline: {
    zeroStorageIngress: true,
    jitterForFrame: () => [0, 0],
    executeTextureFrame(_encoder, frame) { inputs = frame; return {}; },
  }});
  owner.render(null);
  assert.equal(inputs.deferredIndirect, undefined);
  assert.equal(inputs.hasUserFog, true);
  assert.equal(inputs.continuousLaw, continuousLaw);
  assert.equal(owner.diagnostics.renderer.shaderF16, true);
  assert.equal(owner.diagnostics.renderer.nativeBloomFiltering, false);
  f.source.bridge.lastRenderMetadata = null;
  owner.render(null);
  assert.equal(inputs.hasUserFog, false);
  assert.equal(inputs.continuousLaw, undefined);
  await owner.whenIdle();
  owner.dispose();
  drained(f);
});

test('Studio shadows and alpha use the presented camera cut before temporal resolve', async () => {
  const {f} = studioFixture();
  const camera = {
    isPerspectiveCamera: true, near: 0.1, far: 100, layers: {mask: 1},
    projectionMatrix: {elements: [2,0,0,0, 0,2,0,0, 0,0,-1,-1, 0,0,-0.1,0]},
    matrixWorld: {elements: [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]},
    matrixWorldInverse: {elements: [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]},
    getEffectiveFOV() { assert.fail('use the projection captured at the draw'); },
  };
  const input = {scene: {}, camera, visualCamera: {}};
  const source = f.source.render, raster = [], resolved = [];
  let x = 0, failResolve = false;
  f.source.render = (...args) => {
    // The scene bridge may be the first place that has current matrices.
    camera.matrixWorld.elements[12] = x;
    camera.matrixWorldInverse.elements[12] = -x;
    camera.projectionMatrix.elements[0] = 2;
    const temporal = args[6];
    assert.equal(temporal.taaEnabled, true);
    raster.push([temporal.temporalFrameIndex, temporal.taaResetFrame]);
    const result = source(...args);
    camera.projectionMatrix.elements[0] = 20;
    camera.matrixWorldInverse.elements[12] = 55;
    return result;
  };
  const owner = await make(f, {visualPreset: 'studio', visualPipeline: {
    zeroStorageIngress: true, jitterForFrame: () => [0, 0],
    executeTextureFrame(_encoder, frame) {
      resolved.push([frame.frameIndex, frame.resetHistory]);
      assert.equal(frame.projScaleX, 0.5);
      if (frame.frameIndex === 1 && x === 0.2) assert.equal(frame.prevClipFromCurView[12], Math.fround(0.4));
      if (failResolve) throw Error('failed before presentation');
      return {};
    },
  }});
  const draw = (index, reset) => {
    owner.render(input);
    assert.deepEqual(raster.at(-1), [index, reset]);
    assert.deepEqual(resolved.at(-1), [index, reset]);
  };
  try {
    draw(0, true);
    x = 0.2; draw(1, false);
    x = 20; draw(2, true);
    draw(3, false);
    camera.layers.mask = 2; draw(4, true);
    input.scene = {}; draw(5, true);
    input.visualCamera = {};
    owner.render(input, {outputEnabled: false});
    failResolve = true;
    assert.throws(() => owner.render(input), /failed before presentation/);
    failResolve = false;
    draw(6, true);
    draw(7, false);
    owner.resize(32, 16);
    draw(0, true);
    draw(1, false);
    await owner.whenIdle();
  } finally { owner.dispose(); }
});

test('one velocity pass clears a stopped pan while object motion survives until a cut', async () => {
  const {f, compute} = studioFixture();
  const pipeline = await createGpuTextureVisualPipeline(f.device, {
    visualPreset: 'studio', outputFormat: 'rgba16float', sampleCount: 1, enableAutoExposure: false,
  });
  assert.equal(f.calls.modules.filter(m => m.code.includes('fn camera_velocity(')).length, 1);
  const inputs = {
    colorTexture: f.texture(), depthTexture: f.texture(16, 8, 'depth32float'),
    targetTexture: null, hdrPassThrough: true, enableMotionBlur: true, objectMotionTexture: f.texture(),
  };
  const pan = new Float32Array(16);
  pan[0] = pan[5] = pan[15] = 1;
  pan[12] = 0.1;
  const frame = (prevClipFromCurView, resetHistory, cut, moving) => {
    compute.length = 0;
    const start = f.calls.writes.length;
    const encoder = f.device.createCommandEncoder();
    const result = pipeline.executeTextureFrame(encoder, {...inputs, prevClipFromCurView, resetHistory});
    const commands = encoder.finish();
    const clear = commands.passes.find(p => p.descriptor.label === 'f3d-texvis-zero-camera-motion');
    const ran = name => compute.some(([, label]) => label === 'f3d-texvis-' + name);
    assert.equal(result.effectiveReset, cut);
    const objects = !cut && !!inputs.objectMotionTexture;
    assert.equal(ran('cam-vel'), moving && !objects);
    assert.equal(Boolean(clear), !moving && !objects);
    if (clear) assert.deepEqual(clear.descriptor.colorAttachments[0].clearValue, [0, 0, 0, 0]);
    assert.equal(ran('motion-merge'), objects);
    assert.equal(ran('motion-blur-tile'), !cut);
    assert.equal(result.velocityTexture.label, 'f3d-tv-cam-vel');
    const words = name => new Uint32Array(f.calls.writes.slice(start)
      .find(w => w.buffer.descriptor.label === 'f3d-tv-u-' + name).bytes.buffer);
    if (!clear) assert.equal(words('cvel')[18], moving ? 0 : 2);
    assert.equal(Boolean(words('tsr')[15] & 4), !objects && !prevClipFromCurView);
    f.device.queue.submit([commands]);
  };
  frame(pan, false, true, false); // First frame has no usable predecessor.
  frame(pan, false, false, true);
  frame(null, false, false, false);
  frame(pan, true, true, false);
  frame(pan, false, false, true);
  inputs.objectMotionTexture = null;
  frame(pan, false, false, true);
  frame(null, false, false, false);
  pipeline.dispose();
  drained(f);
});

test('SSGI keeps its last complete history when a texture pair cannot be allocated', async () => {
  const {f} = studioFixture(), pass = await createGpuSsgiBitmaskPass(f.device, null, BILATERAL_HALF_TO_FULL_UPSAMPLE_WGSL);
  const rawScratch = f.texture(8, 4);
  const draw = w => {
    const encoder = f.device.createCommandEncoder();
    pass.execute(encoder, {inW: w, inH: 8, halfW: w / 2, halfH: 4,
      prevHdrTexture: f.texture(), linearDepthTexture: f.texture(), halfDepthTexture: f.texture(),
      normalMaterialTexture: f.texture(), velocityTexture: f.texture(), linearSampler: {},
      tanHalfFovX: 1, tanHalfFovY: 1, near: .1, far: 10, frameIndex: f.calls.submissions.length,
      outFullTexture: f.texture(), rawScratch: w === 16 ? rawScratch : null});
    f.device.queue.submit([encoder.finish()]);
    const temporal = f.calls.writes.findLast(w => w.buffer.descriptor.label === 'f3d-ssgi-u-temp');
    return new Uint32Array(temporal.bytes.buffer)[2];
  };
  assert.equal(draw(16), 1);
  const previous = f.calls.textures.slice(), create = f.device.createTexture;
  f.device.createTexture = d => {
    if (d.label === 'f3d-svgf-mom1') throw new Error('failed history pair');
    return create(d);
  };
  assert.throws(() => draw(32), /failed history pair/);
  await new Promise(setImmediate);
  previous.forEach(t => assert.equal(t.destroyed, 0));
  f.calls.textures.slice(previous.length).forEach(t => assert.equal(t.destroyed, 1));
  assert.equal(draw(16), 0);
  assert.equal(pass.allocationCount, 1);
  f.device.createTexture = create;
  f.controls.completion = deferred();
  assert.equal(draw(32), 1);
  previous.forEach(t => assert.equal(t.destroyed, 0));
  f.controls.completion.reject(new Error('lost after submission'));
  await new Promise(setImmediate);
  previous.forEach(t => assert.equal(t.destroyed, 1));
  pass.dispose();
  assert.equal(rawScratch.destroyed, 0);
  drained(f);
});

test('SSGI releases uniforms after a partial second bank', async () => {
  const {f} = studioFixture(), create = f.device.createBuffer;
  let banks = 0;
  f.device.createBuffer = d => {
    if (d.label === 'f3d-ssgi-u-up' && ++banks === 2) throw new Error('incomplete bank');
    return create(d);
  };
  await assert.rejects(createGpuSsgiBitmaskPass(f.device, null, BILATERAL_HALF_TO_FULL_UPSAMPLE_WGSL), /incomplete bank/);
  drained(f);
});

test('only private MRT upsampling can skip the same sky pixels as the compositor', async t => {
  const {f, compute} = studioFixture();
  const pipeline = await createGpuTextureVisualPipeline(f.device, {
    visualPreset: 'studio', sampleCount: 1, outputFormat: 'rgba16float', enableAutoExposure: false,
  });
  t.after(() => pipeline.dispose());
  const inputs = {
    colorTexture: f.texture(), depthTexture: f.texture(16, 8, 'depth32float'),
    gbufNormalMaterialTexture: f.texture(), gbufAlbedoFlagsTexture: f.texture(), gbufReactiveFlagsTexture: f.texture(),
    targetTexture: null, hdrPassThrough: true, far: 7.125,
  };
  const draw = expected => {
    compute.length = 0;
    const encoder = f.device.createCommandEncoder();
    const start = f.calls.writes.length;
    const result = pipeline.executeTextureFrame(encoder, inputs);
    const paired = Boolean(inputs.gbufReactiveFlagsTexture);
    assert.equal(result.hasBentNormal, paired);
    const filter = compute.find(([, label]) => label === 'f3d-ssgi-bitmask-bent-normal')[2];
    assert.deepEqual(compute.filter(([, , pass]) => pass === filter).map(([, name]) => name), [
      'f3d-ssgi-bitmask-bent-normal', 'f3d-ssgi-temporal', 'f3d-svgf-moments', 'f3d-svgf-atrous', 'f3d-svgf-atrous',
      ...(paired ? ['f3d-ssgi-temporal', 'f3d-texvis-ssgi-upsample-paired'] : ['f3d-texvis-bilateral-up']),
    ]);
    assert.equal(compute.filter(([, label]) => label === 'f3d-texvis-ssgi-upsample-paired').length, paired ? 1 : 0);
    assert.equal(compute.filter(([, label]) => label === 'f3d-texvis-bilateral-up').length, paired ? 1 : 2);
    assert.equal(result.aoSsgiTexture === null, expected > 0);
    if (result.hasBentNormal) assert.equal(result.bentNormalTexture === null, expected > 0);
    f.device.queue.submit([encoder.finish()]);
    const uploads = f.calls.writes.slice(start).filter(w =>
      ['f3d-ssgi-u-up', 'f3d-tv-u-up'].includes(w.buffer.descriptor.label));
    assert.deepEqual(uploads.map(w => new Float32Array(w.bytes.buffer)[7]), [expected, expected]);
  };
  draw(0);
  inputs.compositeOnly = true; draw(inputs.far);
  inputs.gbufReactiveFlagsTexture = null; draw(0);
});

test('a near camera folds empty fog and keeps black scatter history for a later room', async t => {
  const {f} = studioFixture();
  const pipeline = await createGpuTextureVisualPipeline(f.device, {
    visualPreset: 'cinematic', outputFormat: 'rgba16float', sampleCount: 1, enableAutoExposure: false,
  });
  t.after(() => pipeline.dispose());
  const inputs = {
    colorTexture: f.texture(), depthTexture: f.texture(16, 8, 'depth32float'),
    gbufNormalMaterialTexture: f.texture(), gbufAlbedoFlagsTexture: f.texture(), gbufReactiveFlagsTexture: f.texture(),
    targetTexture: null, hdrPassThrough: true, isCompositedAlpha: true, compositeOnly: true, near: 2,
    deferredIndirect: {csm3Shadow: {view: {}, cascades: Array.from({length: 3}, () => new Float32Array(16))}},
  };
  const render = (far, folded, historyFlag) => {
    const start = f.calls.writes.length, enc = f.device.createCommandEncoder();
    const pre = pipeline.executePreTransparentComposite(enc, {...inputs, far});
    pipeline.executePostTransparentFinish(enc, pre);
    f.device.queue.submit([enc.finish()]);
    const writes = f.calls.writes.slice(start);
    const flags = label => writes.find(w => w.buffer.descriptor.label.endsWith(label))?.bytes.buffer;
    assert.equal(Boolean(pre.aerialPerspective?.clampOnly), folded);
    assert.equal(Boolean(new Uint32Array(flags('tv-u-comp'))[2] & 128), folded);
    assert.equal(Boolean(flags('u-apply')), !folded);
    assert.equal(Boolean(flags('u-scale')), !folded);
    assert.equal(Boolean(flags('u-froxel-integrate')), !folded);
    const inject = flags('u-froxel-inject');
    assert.equal(Boolean(inject), !folded);
    if (inject) assert.equal(new Uint32Array(inject)[3] & 34, historyFlag);
  };
  render(4.5, true);
  assert.ok(!f.calls.textures.some(t => t.label === 'f3d-tv-atmo-scratch'));
  // Both volumes use [2,6]. Reproject against real zero, then live scatter.
  render(5.9, false, 32);
  render(5.9, false, 0);
  render(4, true);
  render(28, false, 2); // Changed volume bounds force a cut.
  inputs.compositeOnly = false;
  render(4, false, 2);
  inputs.compositeOnly = true;
  inputs.isCompositedAlpha = false;
  render(4, false, 2); // Painting a new sky still requires atmosphere.
});

for (const fault of ['texture', 'uniform', 'extra slot']) test(`recover the previous HDR history after a failed ${fault} allocation`, async () => {
  const {f} = studioFixture();
  const pipeline = await createGpuTextureVisualPipeline(f.device, {
    outputFormat: 'rgba16float', sampleCount: 1, enableAutoExposure: false,
  });
  const encoder = f.device.createCommandEncoder();
  const frame = width => pipeline.executeTextureFrame(encoder, {
    colorTexture: f.texture(width, 8), targetTexture: null, hdrPassThrough: true,
  });
  const initial = frame(16);
  const textures = f.calls.textures.length, buffers = f.calls.buffers.length;
  const method = fault === 'texture' ? 'createTexture' : 'createBuffer';
  const allocate = f.device[method], width = fault === 'extra slot' ? 16 : 32;
  let remaining = fault === 'uniform' ? 2 : 1;
  f.device[method] = d => {
    if (d.label === (method === 'createTexture' ? 'f3d-tv-ssr-full' : 'f3d-tv-u-fout') && !--remaining)
      throw new Error('interrupted allocation');
    return allocate(d);
  };
  assert.throws(() => frame(width), /interrupted allocation/);
  f.device[method] = allocate;
  const partial = [...f.calls.textures.slice(textures), ...f.calls.buffers.slice(buffers)];
  assert.ok(partial.length > 0);
  partial.forEach(value => assert.equal(value.destroyed, 1));
  const retry = frame(16);
  assert.equal(retry.effectiveReset, false);
  assert.equal(retry.allocationCount, initial.allocationCount);
  assert.equal(f.calls.buffers.filter(b => b.descriptor.label === 'f3d-tv-u-fout' && !b.destroyed).length, 3);
  f.device.queue.submit([encoder.finish()]);
  const replacement = f.device.createCommandEncoder();
  const resized = pipeline.executeTextureFrame(replacement, {
    colorTexture: f.texture(32, 8), targetTexture: null, hdrPassThrough: true,
  });
  assert.equal(resized.effectiveReset, true);
  assert.equal(resized.allocationCount, initial.allocationCount + 1);
  f.device.queue.submit([replacement.finish()]);
  pipeline.dispose();
  await new Promise(setImmediate);
  drained(f);
});

test('optional visual textures follow actual draws and are shared between uniform slots', async () => {
  const {f} = studioFixture();
  const pipeline = await createGpuTextureVisualPipeline(f.device, {
    visualPreset: 'studio', outputFormat: 'rgba16float', sampleCount: 1, enableAutoExposure: false,
  });
  const inputs = {
    colorTexture: f.texture(), depthTexture: f.texture(16, 8, 'depth32float'),
    gbufNormalMaterialTexture: f.texture(), gbufAlbedoFlagsTexture: f.texture(), gbufReactiveFlagsTexture: f.texture(),
    targetTexture: null, hdrPassThrough: true,
  };
  const render = () => {
    const encoder = f.device.createCommandEncoder();
    const pre = pipeline.executePreTransparentComposite(encoder, inputs);
    const result = pipeline.executePostTransparentFinish(encoder, pre);
    assert.equal(result.outputTexture, inputs.targetTexture ?? pre.compositedHdrTexture);
    assert.notEqual(result.outputTexture, result.hdrTexture);
    f.device.queue.submit([encoder.finish()]);
  };
  const optional = () => ['synth-norm', 'merged-vel', 'mb-out'].map(name =>
    f.calls.textures.filter(texture => texture.label === 'f3d-tv-' + name).length);
  render();
  assert.deepEqual(optional(), [0, 0, 0]);
  inputs.hasNonGbufferDraws = true;
  inputs.objectMotionTexture = f.texture();
  inputs.enableMotionBlur = true;
  render();
  inputs.targetTexture = f.texture();
  render();
  assert.deepEqual(optional(), [1, 0, 1]);
  pipeline.dispose();
  assert.equal(inputs.targetTexture.destroyed, 0);
  drained(f);
});

test('forward studio presents the uninterrupted scene in one submission without compute', async () => {
  const {f, compute} = studioFixture();
  f.source.forwardStudio = true;
  let done;
  f.source.render = (_input, frame, _color, _depth, _jitter, phase, temporal) => {
    assert.equal(phase, 'all');
    const encoder = f.device.createCommandEncoder();
    encoder.beginRenderPass({colorAttachments: [{view: frame.colorView}]}).end();
    done = temporal.continueScene(encoder);
    return f.source;
  };
  const owner = await make(f);
  const before = f.calls.submissions.length;
  owner.render(null);
  await done;
  assert.equal(f.calls.submissions.length - before, 1);
  assert.equal(f.calls.submissions.at(-1)[0].passes.length, 2);
  assert.equal(compute.length, 0);
  owner.dispose();
  drained(f);
});

test('only extended forward presentation requests a second AgX shoulder',async()=>{
  for(const [forwardExposure,mode] of [[true,'standard'],[true,'extended'],[false,'extended']]){
    const {f}=studioFixture();
    f.source.forwardStudio=forwardExposure;
    const owner=await make(f,{forwardExposure,target:{format:'rgba16float',srgbView:false,toneMappingMode:mode}});
    try{
      assert.equal(f.calls.modules.some(m=>m.code.includes('let peak_rgb=')),forwardExposure && mode==='extended');
    }finally{owner.dispose();}
  }
});

for(const sampleCount of [1,4]) test(`automatic forward output samples ${sampleCount}x scene depth and meters once`, async () => {
  const {f,compute}=studioFixture();
  f.source.forwardStudio=true;
  const owner=await make(f,{forwardExposure:true,target:{alphaMode:'premultiplied'},renderTarget:{sampleCount}});
  const camera={isPerspectiveCamera:true,projectionMatrix:{elements:[1,0,0,0,0,2,0,0,-0.25,0.5]},near:0.1,far:100};
  const contactWater=new Float32Array([1,0,0,0,0,1,0,0,0,0,-1,-.6]);
  f.source.bridge={lastRenderMetadata:{contactWater}};
  owner.render({camera});
  assert.equal(owner.diagnostics.renderer.contactActive,true);
  const packet=f.calls.writes.at(-1).bytes;
  const size=240-12; // from contact.w through the fourth support
  const tail=new Float32Array(packet.buffer,packet.byteOffset+packet.byteLength-size,17);
  assert.deepEqual([...tail],[1,.5,.125,.25,0,...contactWater]);
  assert.equal(owner.diagnostics.renderer.studioSweep,false);
  assert.equal(owner.diagnostics.renderer.sensorGlare,true);
  assert.equal(owner.diagnostics.renderer.autoExposureEnabled,true);
  assert.equal(compute.length,2);
  const glare=()=>f.calls.submissions.at(-1)[0].passes.at(-1).bindings.entries.find(e=>e.binding===3).resource.texture;
  const atlas=glare();
  assert.equal(atlas.format,'rgba16float');
  assert.deepEqual([atlas.width,atlas.height],[384,144]);
  const depth=()=>f.calls.submissions.at(-1)[0].passes.at(-1).bindings.entries.find(e=>e.binding===7).resource.texture;
  const first=depth();
  assert.equal(first.sampleCount,sampleCount);
  assert.equal(first,f.sceneFrames[0].frame.depthView.texture);
  const contactGround=new Float32Array([0,-1,-5,.1,0,1,0,2,1,0,0,1,.2,.3,.5,1]);
  f.source.bridge.lastRenderMetadata={contactGround};
  owner.render({camera});
  assert.equal(owner.diagnostics.renderer.studioSweep,true);
  const ground=f.calls.writes.at(-1).bytes;
  assert.deepEqual([...new Float32Array(ground.buffer,ground.byteOffset+ground.byteLength-size,21)],
    [-1,.5,.125,.25,0,...contactGround]);
  const pair=new Float32Array([...contactGround,0,.4,0,0,-1,0,1,1,.9,.8,.7,2,1,0,1,1,0,0,0,2]);
  f.source.bridge.lastRenderMetadata={contactGround:pair};
  owner.render({camera});
  const multi=f.calls.writes.at(-1).bytes;
  const payload=new Float32Array(multi.buffer,multi.byteOffset+multi.byteLength-size,size/4);
  assert.deepEqual([...payload.slice(0,41)],[-2,.5,.125,.25,0,...pair]);
  assert.ok(payload.slice(41).every(x=>x===0));
  const contactSky=new Float32Array([1,0,0,.1,0,1,0,.5,0,.6,-.8,.65,.4,.55,.7,1,0,0,-2,.3,1,2,6,8]);
  f.source.bridge.lastRenderMetadata={contactSky,cloudShade:0.375};
  owner.render({camera});
  assert.equal(owner.diagnostics.renderer.daylightSky,true);
  assert.equal(owner.diagnostics.renderer.studioSweep,false);
  const sky=f.calls.writes.at(-1).bytes;
  assert.deepEqual([...new Float32Array(sky.buffer,sky.byteOffset+sky.byteLength-size,29)],
    [2,.5,.125,.25,.375,...contactSky]);
  // Without the projected mask, keep the sky basis instead of reading
  // a model center as the world X axis. Cloud settings stay independent.
  const contactSun=new Float32Array([1,0,0,.4,0,1,0,.6,-.8,.19,.56,1]);
  f.source.bridge.lastRenderMetadata={contactSun,contactGround,cloudShade:0.625};
  owner.render({camera});
  const solar=f.calls.writes.at(-1).bytes;
  assert.deepEqual([...new Float32Array(solar.buffer,solar.byteOffset+solar.byteLength-size,24)],
    [3,.5,.125,.25,0,...contactSun,...contactSun.slice(8),contactSun[3],contactSun[7],.625]);
  const contactCatcher=new Float32Array([0,1,0,2,1,0,0,0,0,0,1,0,.1,0,0,0]);
  f.source.bridge.lastRenderMetadata={contactCatcher};
  owner.render({camera});
  const floor=f.calls.writes.at(-1).bytes;
  assert.deepEqual([...new Float32Array(floor.buffer,floor.byteOffset+floor.byteLength-size,21)],
    [5,.5,.125,.25,0,...contactCatcher]);
  const contactLamp=new Float32Array([.5,.5,.02,.25,1,.9,.5,0]);
  f.source.bridge.lastRenderMetadata={contactLamp};
  owner.render({camera},{output:{toneMapping:'reinhard',exposure:.25}});
  const lamp=f.calls.writes.at(-1).bytes;
  assert.deepEqual([...new Float32Array(lamp.buffer,lamp.byteOffset+lamp.byteLength-size,13)],
    [4,.5,.125,.25,0,...contactLamp]);
  assert.equal(owner.diagnostics.renderer.sensorGlare,false);
  owner.render({camera});
  const auto=f.calls.writes.at(-1).bytes;
  assert.equal(new DataView(auto.buffer,auto.byteOffset).getFloat32(auto.byteLength-size,true),0);
  owner.render({camera:{isOrthographicCamera:true}});
  const reset=f.calls.writes.at(-1).bytes;
  assert.ok(new Float32Array(reset.buffer,reset.byteOffset+reset.byteLength-size,size/4).every(x=>x===0));
  assert.equal(owner.diagnostics.renderer.contactActive,false);
  assert.equal(owner.diagnostics.renderer.daylightSky,false);
  assert.equal(owner.diagnostics.renderer.studioSweep,false);
  assert.equal(owner.diagnostics.renderer.sensorGlare,false);
  assert.equal(depth(),first);
  owner.setSize(32,16);
  owner.render({camera});
  assert.notEqual(depth(),first);
  assert.equal(depth().width,32);
  assert.equal(glare(),atlas,'a resize does not allocate another glare pyramid');
  await owner.whenIdle();
  owner.dispose();
  drained(f);
});

for(const options of [{renderTarget:{depthFormat:null}},{logarithmicDepthBuffer:true}])
test(`forward lens uses metered color without sampling ${options.renderTarget?'missing':'logarithmic'} depth`,async()=>{
  const {f,compute}=studioFixture();
  f.source.forwardStudio=true;
  const owner=await make(f,{forwardExposure:true,...options});
  const camera={isPerspectiveCamera:true,projectionMatrix:{elements:[1,0,0,0,0,2]},near:0.1,far:100};
  try{
    owner.render({camera});
    assert.equal(owner.diagnostics.renderer.contactActive,false);
    assert.equal(owner.diagnostics.renderer.sensorGlare,true);
    const bindings=f.calls.submissions.at(-1)[0].passes.at(-1).bindings.entries.map(e=>e.binding);
    assert.deepEqual(bindings.sort(),[0,1,2,3,4]);
    assert.equal(compute.length,2);
    const enabled=()=>{
      const packet=f.calls.writes.at(-1).bytes;
      return new DataView(packet.buffer,packet.byteOffset,packet.byteLength).getFloat32(packet.byteLength-24,true);
    };
    assert.equal(enabled(),1);
    const bytes=f.calls.writes.at(-1).bytes;
    const packet=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength);
    assert.equal(packet.getFloat32(bytes.byteLength-32,true),0);
    assert.equal(packet.getFloat32(bytes.byteLength-28,true),1,'a lens-only frame retains its vertical focal length');
    f.source.bridge={lastRenderMetadata:{hasArrayViews:true}};
    owner.render({camera});
    assert.equal(enabled(),0,'a split view cannot share a lens');
    assert.equal(owner.diagnostics.renderer.sensorGlare,false);
    await owner.whenIdle();
  }finally{owner.dispose();}
  drained(f);
});

test('forward output honors exposure edits, distinguishes explicit AgX and clears a stale glare binding', async () => {
  const {f,compute} = studioFixture();
  f.source.forwardStudio = true;
  const owner = await make(f, {forwardExposure:true});
  const camera = {isPerspectiveCamera:true, projectionMatrix:{elements:[1,0,0,0,0,2]}, near:0.1, far:100};
  function present(automaticTone, exposure) {
    owner.render({camera, automaticTone}, {output:{toneMapping:'agx', exposure}});
    const write = f.calls.writes.findLast(w => w.buffer.descriptor.label === 'f3d-auto-exposure-u').bytes;
    const meter = new DataView(write.buffer, write.byteOffset);
    const bytes = f.calls.writes.at(-1).bytes, output = new DataView(bytes.buffer, bytes.byteOffset);
    return [output.getUint32(4,true), meter.getFloat32(32,true), meter.getFloat32(36,true),
      Boolean(meter.getUint32(8,true) & 8), output.getFloat32(bytes.byteLength - 240 + 8, true)];
  }
  try {
    assert.deepEqual(present(true,1), [7,Math.fround(0.6),3,true,1]);
    assert.deepEqual(present(false,0.85), [5,1,1,false,0]);
    assert.equal(owner.diagnostics.renderer.contactActive,true);
    assert.equal(owner.diagnostics.renderer.exposureLocked,true);
    assert.deepEqual(present(false,0.5), [5,1,1,false,0]);
    assert.equal(parameters(f).at(-1)[0],0.5);
    assert.equal(compute.length,4,'manual edits do not rerun histogram or adaptation');
    assert.deepEqual(present(false,1), [5,Math.fround(0.96),Math.fround(1.12),true,1]);
    assert.equal(owner.diagnostics.renderer.exposureLocked,false);
    assert.equal(compute.length,6);
    const lastMeter = f.calls.writes.findLast(w => w.buffer.descriptor.label === 'f3d-auto-exposure-u').bytes;
    assert.equal(lastMeter[8] & 1,1,'returning to auto reinitializes the meter');
    f.source.bridge = {lastRenderMetadata:{panelLighting:true}};
    assert.deepEqual(present(true,1), [5,Math.fround(0.08),3,true,1]);
  } finally { owner.dispose(); }
  drained(f);
});

test('forward budget waits for sustained completion pressure and recovers without changing scene resolution', async t => {
  const {f} = studioFixture();
  f.source.forwardStudio = true;
  const owner = await make(f, {forwardExposure:true, renderTarget:{sampleCount:4}});
  const camera = {isPerspectiveCamera:true, projectionMatrix:{elements:[1,0,0,0,0,2]}, near:0.1, far:100};
  let now = 0;
  t.mock.method(performance, 'now', () => now);
  async function sample(duration) {
    const pending = deferred();
    f.controls.completion = pending;
    const previous = owner.diagnostics.renderer.forwardBudget;
    const lens = [], contacts = [];
    for (let i=0; i<24; i++) {
      owner.render({camera});
      const bytes = f.calls.writes.at(-1).bytes;
      const packet = new DataView(bytes.buffer,bytes.byteOffset);
      const active = owner.diagnostics.renderer.contactActive;
      assert.equal(packet.getFloat32(bytes.byteLength-240,true)!==0,active,
        'the glare fade must not enable an unreported depth gather');
      const sun=f.source.bridge?.lastRenderMetadata?.contactSun;
      if(sun){
        assert.equal(active,true);
        assert.equal(packet.getFloat32(bytes.byteLength-240+108,true),.5);
      }
      contacts.push(active ? 1-packet.getFloat32(bytes.byteLength-240+(sun?112:28),true) : 0);
      lens.push(packet.getFloat32(bytes.byteLength-240+8,true));
    }
    if (previous!==owner.diagnostics.renderer.forwardBudget) {
      const down = owner.diagnostics.renderer.forwardBudget==='frame-pressure';
      const levels = Array.from({length:24},(_,i)=>(down ? Math.max(0,7-i)/8 : Math.min(8,i+1)/8));
      assert.deepEqual(lens,levels.map(level=>level**2));
      assert.deepEqual(contacts,levels,'ordinary contact shading fades instead of switching abruptly');
    }
    now += duration;
    pending.resolve();
    await Promise.resolve();
    return owner.diagnostics.renderer.forwardBudget;
  }
  try {
    for (const ms of [25,25,300,25,25,25]) assert.equal(await sample(ms), 'standard');
    for (let i=0; i<6; i++) assert.equal(await sample(8), 'frame-pressure');
    assert.equal(owner.diagnostics.renderer.sensorGlare,false);
    assert.equal(owner.diagnostics.renderer.contactActive,false);
    assert.equal(owner.diagnostics.renderer.budgetSamples,11);
    assert.equal(await sample(16),'standard');
    assert.equal(owner.diagnostics.renderer.sensorGlare,true);
    assert.equal(owner.diagnostics.renderer.contactActive,true);
    // Failed upgrades double the earliest retry interval, capped at
    // 24 valid samples. Every transition must still follow the fade above.
    for (const recovery of [12,24,24]) {
      f.source.bridge={lastRenderMetadata:recovery===12?
        {contactSun:new Float32Array([1,0,0,0,0,1,0,0,1,.015,0,1])}:{}};
      for (let i=0;i<3;i++) assert.equal(await sample(25),'standard');
      for (let i=0;i<recovery;i++) assert.equal(await sample(8),'frame-pressure');
      assert.equal(await sample(16),'standard');
    }
    for (let i=0;i<9;i++) assert.equal(await sample(16),'standard');
    for (let i=0;i<3;i++) assert.equal(await sample(25),'standard');
    for (let i=0;i<6;i++) assert.equal(await sample(8),'frame-pressure');
    assert.equal(await sample(16),'standard','stable recovery resets the retry interval');
    for (const {frame} of f.sceneFrames) {
      const {width,height,sampleCount} = frame.colorView.texture;
      assert.deepEqual([width,height,sampleCount],[16,8,4]);
    }
    assert.equal(f.factoryOptions.sampleCount,4);
    owner.setSize(2880,1620);
    owner.render({camera});
    assert.equal(owner.diagnostics.renderer.forwardBudget,'pixel-limit');
    assert.equal(owner.diagnostics.renderer.sensorGlare,false);
    assert.equal(owner.diagnostics.renderer.contactActive,true);
    await owner.whenIdle();
  } finally { owner.dispose(); }
  drained(f);
});

test('forward pressure ignores failed fences and late samples from a previous size or disposed view', async t => {
  const {f} = studioFixture();
  f.source.forwardStudio = true;
  const owner = await make(f, {forwardExposure:true});
  const camera = {isPerspectiveCamera:true, projectionMatrix:{elements:[1,0,0,0,0,2]}, near:0.1, far:100};
  let now = 0;
  t.mock.method(performance, 'now', () => now);
  const sample = async (ms, action) => {
    const fence = f.controls.completion = deferred();
    for (let i=0;i<24;i++) owner.render({camera});
    now += ms;
    if (action==='external') f.canvas.width = 20;
    if (action==='resize') owner.setSize(24,12);
    if (action==='roundtrip') { owner.setSize(32,16); owner.setSize(24,12); }
    if (action==='dispose') {
      owner.dispose();
      performance.now.mock.mockImplementation(() => assert.fail('no timing after disposal'));
    }
    if (action==='reject') fence.reject(new Error('probe failed'));
    else fence.resolve();
    await Promise.resolve();
  };
  try {
    await sample(25); await sample(25); await sample(25,'reject');
    await sample(25); await sample(25);
    assert.equal(owner.diagnostics.renderer.forwardBudget,'standard','rejected probe interrupts a streak');
    await sample(25,'external');
    assert.equal(owner.diagnostics.renderer.budgetSamples,4,'external size changes invalidate a pending probe');
    owner.setSize(16,8);
    await sample(25,'resize');
    assert.equal(owner.diagnostics.renderer.budgetSamples,4);
    await sample(25,'roundtrip');
    assert.equal(owner.diagnostics.renderer.budgetSamples,4,'a replacement canvas can have the same dimensions');
    await sample(25); await sample(25);
    owner.setSize(32,16);
    await sample(25); await sample(19);
    assert.equal(owner.diagnostics.renderer.forwardBudget,'standard','a new target starts a fresh streak');
    for (let i=0;i<3;i++) await sample(25);
    assert.equal(owner.diagnostics.renderer.forwardBudget,'standard');
    f.source.bridge = {lastRenderMetadata:{contactSky:new Float32Array(16)}};
    for (const ms of [8,8,14,8,8,8,8,8,8]) {
      await sample(ms);
      assert.equal(owner.diagnostics.renderer.forwardBudget,'frame-pressure');
      assert.equal(owner.diagnostics.renderer.daylightSky,true);
    }
    await sample(16);
    assert.equal(owner.diagnostics.renderer.forwardBudget,'standard');
    await sample(25,'dispose');
    assert.equal(owner.diagnostics.renderer,null);
  } finally { owner.dispose(); }
  drained(f);
});

test('fallback adapter protects daylight and manual exposure, including after a split view', async () => {
  const {f} = studioFixture();
  f.device.adapterInfo = {isFallbackAdapter:true};
  f.source.forwardStudio = true;
  f.source.bridge = {lastRenderMetadata:{contactSky:new Float32Array(16)}};
  const owner = await make(f,{forwardExposure:true});
  const camera = {isPerspectiveCamera:true, projectionMatrix:{elements:[1,0,0,0,0,2]}, near:0.1, far:100};
  try {
    for (let i=0;i<26;i++) {
      camera.isArrayCamera = i===24;
      owner.render({camera},{output:{exposure:1.3}});
      const d = owner.diagnostics.renderer;
      assert.equal(d.forwardBudget,'fallback-adapter');
      assert.equal(d.sensorGlare,false);
      assert.equal(d.daylightSky,!camera.isArrayCamera);
      assert.equal(d.exposureLocked,true);
      await Promise.resolve();
    }
    assert.equal(owner.diagnostics.renderer.budgetSamples,0);
    const contactSun=new Float32Array([1,0,0,0,0,1,0,0,1,.015,0,1]);
    f.source.bridge.lastRenderMetadata={contactSun};
    for(const [y,twilight,pressure] of [[.015,.5,1],[1e-6,1,1],[.19,0,0]]){
      contactSun[9]=y;
      owner.render({camera});
      const bytes=f.calls.writes.at(-1).bytes;
      const p=new Float32Array(bytes.buffer,bytes.byteOffset+bytes.byteLength-240);
      assert.deepEqual([p[3],p[27],p[28]],[3,twilight,pressure]);
    }
    for(const [name,value,mode] of [
      ['contactCatcher',[0,1,0,2,1,0,0,0,0,0,1,0,.1,0,0,0],5],
      ['contactLamp',[.5,.5,.02,.25,1,.9,.5,0],4],
    ]){
      f.source.bridge.lastRenderMetadata={[name]:new Float32Array(value)};
      owner.render({camera},{output:{exposure:1.3}});
      const bytes=f.calls.writes.at(-1).bytes;
      assert.equal(new DataView(bytes.buffer,bytes.byteOffset).getFloat32(bytes.byteLength-240+12,true),mode);
    }
    f.source.bridge.lastRenderMetadata={};
    owner.render({camera});
    assert.equal(owner.diagnostics.renderer.contactActive,false);
  } finally { owner.dispose(); }
  drained(f);
});

test('forward exposure follows presented camera snapshots across cuts and smooth motion', async () => {
  const {f, compute} = studioFixture();
  f.source.forwardStudio = true;
  const owner = await make(f, {forwardExposure: true});
  const a = {}, b = {};
  const view = (visualCamera, x = 0, yaw = 0, scale = 2, ortho = false) => ({
    visualCamera,
    scene: {get children() { assert.fail('metering must not traverse the scene'); }},
    camera: {
      isPerspectiveCamera: !ortho, isOrthographicCamera: ortho, near: 0.1, far: 100,
      getEffectiveFOV() { assert.fail('use the captured projection'); },
      projectionMatrix: {elements: [2,0,0,0, 0,scale,0,0, 0,0,-1,ortho ? 0 : -1, 0,0,-0.1,ortho ? 1 : 0]},
      matrixWorld: {elements: [Math.cos(yaw),0,-Math.sin(yaw),0, 0,1,0,0, Math.sin(yaw),0,Math.cos(yaw),0, x,0,0,1]},
    },
  });
  const {writes} = f.calls;
  let frames = 0;
  function present(input, reset, reason) {
    owner.render(input);
    const meter = writes.filter(({buffer}) => buffer.descriptor.label === 'f3d-auto-exposure-u');
    assert.equal(meter.length, ++frames, reason);
    const {bytes} = meter.at(-1);
    assert.equal(new DataView(bytes.buffer, bytes.byteOffset).getUint32(8, true) & 1, reset, reason);
    assert.equal(compute.length, 2 * frames, 'one histogram and reduction per presentation');
  }
  present(view(a), 1, 'first frame');
  present(view(a, 0.1, 0.1), 0, 'queued copy during a pan');
  owner.render(view(b), {outputEnabled: false});
  f.sourceControls.renderError = Error('prepare source first');
  assert.throws(() => owner.render(view(b)), /prepare source first/);
  f.sourceControls.renderError = null;
  present(view(a), 0, 'offscreen and failed draws leave the last view intact');
  present(view(b), 1, 'new camera at identical pose');
  present(view(b), 0, 'same view');
  const rolled = view(b);
  rolled.camera.matrixWorld.elements.splice(0, 8, 0, 1, 0, 0, -1, 0, 0, 0);
  present(rolled, 1, 'quarter roll at the same position and heading');
  present(rolled, 0, 'settled roll');
  rolled.camera.projectionMatrix.elements[8] = 1;
  present(rolled, 1, 'shift to a different tile');
  present(rolled, 0, 'same tile');
  present(view(b), 1, 'return to the original view');
  present(view(b, 8), 1, 'teleport');
  present(view(b, 8, 1.5), 1, 'turn');
  present(view(b, 8, 1.5, 4), 1, 'perspective zoom');
  present(view(b, 8, 1.5, 4, true), 1, 'projection change');
  present(view(b, 8, 1.5, 2, true), 1, 'orthographic zoom');
  present(view(b, 8, 1.5, 2, true), 0, 'repeat orthographic view');
  owner.setSize(32, 16);
  present(view(b, 8, 1.5, 2, true), 1, 'resize');
  present(view(b, 8, 1.5, 2, true), 0, 'settled size');
  // The same orbit in three world-unit conventions, with a cut at the end.
  for (const unit of [1, 0.001, 100]) {
    const orbit = x => {
      const input = view(a, x * unit, 0, 1 / Math.tan(Math.PI / 8));
      input.camera.near = unit;
      input.camera.far = 10000 * unit;
      return input;
    };
    present(orbit(0), 1, 'new lens');
    present(orbit(9.5), 0, 'smooth H2 orbit');
    present(orbit(590), 1, 'abrupt H2 jump');
    const ortho = x => view(b, x * unit, 0, 1 / (30 * unit), true);
    present(ortho(0), 1, 'orthographic camera');
    present(ortho(9.5), 0, 'orthographic pan');
    present(ortho(590), 1, 'orthographic jump');
  }
  await owner.whenIdle();
  owner.dispose();
  drained(f);
});

test('a failed combined submit rejects the opaque fence without replay or motion publication', async () => {
  const {f} = studioFixture();
  Object.assign(f.device.limits, {maxColorAttachments: 8, maxColorAttachmentBytesPerSample: 64});
  let done, draws = 0, commits = 0, attempts = 0;
  f.source.forwardMrt = true;
  f.source.render = (_input, frame, _color, _depth, _jitter, phase, temporal) => {
    draws++;
    assert.equal(phase, 'opaque');
    const encoder = f.device.createCommandEncoder();
    encoder.beginRenderPass({colorAttachments: [{view: frame.colorView}]}).end();
    done = temporal.continueScene(encoder);
    return {bridge: {lastRenderMetadata: {commitMotion() { commits++; }}}};
  };
  const owner = await make(f, {visualPreset: 'studio'});
  const failure = new Error('combined submit failed');
  f.device.queue.submit = () => { attempts++; throw failure; };
  assert.throws(() => owner.render(null), error => error === failure);
  await assert.rejects(done, error => error === failure);
  assert.equal(owner.failed, true);
  assert.deepEqual([draws, attempts, commits], [1, 1, 0]);
  owner.dispose();
  drained(f);
});

for (const failAt of [1, 2, 0]) test(`mixed HDR submissions keep independent fences (failure at ${failAt || 'neither'})`, async () => {
  const {f} = studioFixture();
  Object.assign(f.device.limits, {maxColorAttachments: 8, maxColorAttachmentBytesPerSample: 64});
  const fences = [], events = [], failure = new Error('mixed submit failed');
  f.source.forwardMrt = true;
  f.source.render = (_input, frame, _color, _depth, _jitter, phase, temporal) => {
    events.push(phase);
    const encoder = f.device.createCommandEncoder();
    encoder.beginRenderPass({label: phase, colorAttachments: [{view: frame.colorView}]}).end();
    fences.push(temporal.continueScene(encoder));
    return {bridge: {lastRenderMetadata: {hasTransparentDraws: true, commitMotion() { events.push('motion'); }}}};
  };
  const owner = await make(f, {visualPreset: 'studio'});
  f.device.queue.submit = ([command]) => {
    events.push('submit ' + command.passes[0].descriptor.label);
    if (fences.length === failAt) throw failure;
  };
  if (failAt) assert.throws(() => owner.render(null), error => error === failure);
  else owner.render(null);
  assert.deepEqual(events, ['opaque', 'submit opaque', 'transparent', 'submit transparent', 'motion'].slice(0, failAt ? failAt * 2 : 5));
  assert.equal(owner.failed, Boolean(failAt));
  for (const [i, fence] of fences.entries()) {
    if (i + 1 === failAt) await assert.rejects(fence, error => error === failure);
    else await fence;
  }
  owner.dispose();
  drained(f);
});

test('all existing tone operators and per-use exposure reach the real output packet without recompilation', async () => {
  const f = fixture(), r = await make(f, {output: {toneMapping: 'neutral', exposure: 0.5}});
  const pipelines = f.calls.pipelines.length;
  for (const mode of ANIMATION_TONE_MAPPINGS) r.render(null, {output: {toneMapping: mode, exposure: 2}});
  r.render(null);
  assert.deepEqual(parameters(f), [...ANIMATION_TONE_MAPPINGS.map((_, i) => [2, i, 0, 2]), [0.5, 6, 0, 2]]);
  assert.equal(f.calls.pipelines.length, pipelines);
  assert.match(f.calls.modules[0].code, /color=linear_to_srgb\(color\);/);
  assert.match(f.calls.modules[0].code, /color=srgb_to_linear\(color\);/);
  r.dispose(); drained(f);
});

test('HDR defaults and target options are captured before initialization yields', async () => {
  const f = fixture(), output = {exposure: 2}, renderTarget = {sampleCount: 4};
  const promise = make(f, {output, renderTarget}); output.exposure = 5; renderTarget.sampleCount = 1;
  const r = await promise; r.render(null);
  assert.equal(f.factoryOptions.sampleCount, 4); assert.equal(parameters(f)[0][0], 2);
  r.dispose();
});

test('HDR output captures its primaries before preparation and preserves the linear scene target', async () => {
  const f = fixture(), matrix = [.9, .1, 0, .2, .8, 0, 0, .05, .95];
  const expected = matrix.map(Math.fround);
  const promise = make(f, {outputColorSpace: 'srgb', outputColorMatrix: matrix, sourceOutput: true,
    target: {srgbView: false}, output: {toneMapping: 'none'}});
  matrix.fill(7);
  const r = await promise;
  r.render(null);
  assert.equal(f.factoryOptions.format, 'rgba16float');
  assert.equal(r.rendererOptions.format, 'bgra8unorm');
  assert.match(f.calls.modules[0].code, /color=info.output_matrix\*color;/);
  const view = new DataView(f.calls.writes[0].bytes.buffer);
  const stored = [0, 1, 2].flatMap(column => [0, 1, 2].map(row => view.getFloat32(16 + column * 16 + row * 4, true)));
  assert.deepEqual(stored, expected);
  assert.equal(f.calls.submissions.length, 2);
  assert.equal(r.diagnostics.renderer.outputBytes, 64);
  r.dispose(); drained(f);
});

test('changing output conversion preserves the scene renderer, linear history and canvas ownership', async () => {
  const f = fixture(), r = await make(f);
  r.render(null);
  const history = f.sceneFrames[0].frame.colorView.texture;
  const textures = f.calls.textures.length, firstBuffer = f.calls.buffers[0];
  const matrix = [.9, .1, 0, .2, .8, 0, 0, .05, .95], expected = matrix.map(Math.fround);
  const compilation = deferred(); f.controls.compile = compilation;
  const preparing = r.prepare({outputColorSpace: 'linear', outputColorMatrix: matrix, sourceOutput: true});
  matrix.fill(9);
  assert.throws(() => r.render(null), {code: 'GPU_CANVAS_REENTRANT'});
  compilation.resolve(); await preparing; f.controls.compile = null;
  r.render(null, {loadOp: 'load', depthLoadOp: 'load', clearColor: [-1, 0, 0, 1]});
  assert.equal(f.sceneFrames[1].frame.colorView.texture, history);
  assert.equal(f.sceneFrames[1].frame.loadOp, 'load');
  assert.equal(f.calls.textures.length, textures);
  assert.equal(f.sceneDisposed, 0); assert.equal(f.unconfigured, 0);
  assert.equal(firstBuffer.destroyed, 1);
  const packet = f.calls.writes.at(-1).bytes, view = new DataView(packet.buffer);
  assert.deepEqual([0, 1, 2].flatMap(column => [0, 1, 2].map(row => view.getFloat32(16 + column * 16 + row * 4, true))), expected);
  const output = f.calls.submissions.at(-1)[0].passes[0];
  assert.equal(output.pipeline.fragment.targets[0].format, 'bgra8unorm', 'plain base view remains legal on an sRGB-view canvas');
  assert.doesNotMatch(output.pipeline.fragment.module.code, /color=linear_to_srgb\(color\);/);
  const count = f.calls.pipelines.length;
  await r.prepare();
  await r.prepare({outputColorSpace: 'linear', outputColorMatrix: expected, sourceOutput: true});
  assert.equal(f.calls.pipelines.length, count, 'unchanged output prepares only the scene');
  await r.prepare({outputColorSpace: 'linear', sourceOutput: false});
  r.render(null, {loadOp: 'load'});
  assert.equal(f.sceneFrames[2].frame.colorView.texture, history);
  assert.equal(f.calls.submissions.at(-1)[0].passes[0].pipeline.fragment.targets[0].format, 'bgra8unorm');
  r.dispose(); drained(f);
});

test('failed output compilation leaves the previous output and linear history usable', async () => {
  const f = fixture(), r = await make(f);
  r.render(null);
  const history = f.sceneFrames[0].frame.colorView.texture, original = f.calls.buffers[0];
  f.controls.pipelineFailure = new Error('output conversion failed');
  await assert.rejects(r.prepare({outputColorSpace: 'linear', sourceOutput: true}), /output conversion failed/);
  assert.equal(r.failed, false); assert.equal(original.destroyed, 0);
  r.render(null, {loadOp: 'load'});
  assert.equal(f.sceneFrames[1].frame.colorView.texture, history);
  assert.equal(f.calls.submissions.at(-1)[0].passes[0].pipeline.fragment.targets[0].format, 'bgra8unorm-srgb');
  f.controls.pipelineFailure = null;
  await r.prepare({outputColorSpace: 'linear', sourceOutput: true});
  r.render(null, {loadOp: 'load'});
  assert.equal(f.sceneFrames[2].frame.colorView.texture, history);
  assert.equal(original.destroyed, 1);
  r.dispose(); drained(f);
});

test('resizing retains HDR dependencies until both submitted passes finish', async () => {
  const f = fixture(), r = await make(f, {renderTarget: {sampleCount: 4}});
  r.render(null); const old = f.calls.textures.slice(), fence = deferred();
  f.controls.completion = fence; r.resize(32, 16); r.render(null);
  assert.equal(f.sceneFrames[1].frame.colorView.texture.width, 32);
  assert.equal(f.presented[1].width, 32);
  old.forEach(t => assert.equal(t.destroyed, 0));
  assert.equal(r.diagnostics.renderer.hdr.retiredTargets, 1);
  fence.resolve(); await r.whenIdle(); old.forEach(t => assert.equal(t.destroyed, 1));
  r.dispose(); drained(f);
});

test('suspension performs neither source nor output work, and resumption uses current pixel size', async () => {
  const f = fixture(), r = await make(f);
  r.resize(0, 8); r.render(null);
  assert.equal(r.lastFrameRendered, false); assert.equal(f.presented.length, 0);
  assert.equal(f.calls.submissions.length, 0);
  r.setSize(8, 4, 2); r.render(null);
  assert.equal(r.lastFrameRendered, true); assert.equal(f.presented[0].width, 16);
  r.dispose(); drained(f);
});

test('persistent linear color and depth can be loaded independently across presentations', async () => {
  for (const format of ['rgba8unorm', 'rgba16float', 'rgba32float']) {
    const f = fixture(), r = await make(f, {renderTarget: {format}});
    r.render(null);
    r.render(null, {loadOp: 'load'});
    r.render(null, {depthLoadOp: 'load'});
    await r.whenIdle();
    const [first, color, depth] = f.sceneFrames.map(entry => entry.frame);
    assert.equal(first.colorView.texture.format, format);
    assert.equal(color.loadOp, 'load');
    assert.equal(color.colorView.texture, first.colorView.texture);
    assert.equal(depth.depthLoadOp, 'load');
    assert.equal(depth.depthView.texture, first.depthView.texture);
    assert.equal(f.presented.length, 3);
    r.dispose(); drained(f);
  }
});

test('invalid frame output, alpha and load operations fail before scene or output submission', async () => {
  const f = fixture(), r = await make(f);
  for (const frame of [{output: {exposure: NaN}}, {output: {toneMapping: 'unknown'}}, {output: {format: 'rgba16float'}},
    {loadOp: 'discard'}, {depthLoadOp: 'store'}, {stencilLoadOp: null},
    {clearColor: [0, 0, 0, 0]}, {clearColor: [0, 0, Infinity, 1]}]) {
    assert.throws(() => r.render(null, frame));
    assert.equal(f.calls.submissions.length, 0); assert.equal(r.failed, false);
  }
  r.render(null); assert.equal(f.calls.submissions.length, 2); r.dispose();
});

test('source admission failures remain retryable and never present an incomplete HDR image', async () => {
  const f = fixture(), r = await make(f);
  f.sourceControls.renderError = Error('prepare source first');
  assert.throws(() => r.render(null), /prepare source/);
  assert.equal(f.calls.submissions.length, 0); assert.equal(r.failed, false);
  f.sourceControls.renderError = null; await r.prepare(); r.render(null);
  assert.equal(f.calls.submissions.length, 2); r.dispose();
});

test('automatic forward HDR preserves 4x color, resolve and depth from 4K to 6K', async () => {
  const {f} = studioFixture();
  const options = {forwardExposure: true, target: {width: 3840, height: 2160},
    renderTarget: {sampleCount: 4, depthFormat: 'depth32float'}};
  const r = await make(f, options);
  try {
    for (const [width, height] of [[3840, 2160], [6144, 3456], [3456, 6144]]) {
      r.resize(width, height);
      r.render(null);
      const {colorView, resolveTarget, depthView} = f.sceneFrames.at(-1).frame;
      for (const [view, samples] of [[colorView, 4], [resolveTarget, 1], [depthView, 4]]) {
        const texture = view.texture;
        assert.deepEqual([texture.width, texture.height, texture.sampleCount], [width, height, samples]);
      }
      await r.whenIdle();
    }
    // A full portrait and landscape image exhaust the overlap budget.
    // A third allocation must wait for the first one's actual fence.
    const fence = f.controls.completion = deferred();
    try {
      r.resize(6144, 3456);
      r.render(null);
      r.resize(3840, 2160);
      assert.throws(() => r.render(null), {code: 'GPU_TARGET_BUDGET'});
    } finally { fence.resolve(); }
    await r.whenIdle();
    r.render(null);
    await r.whenIdle();
    const count = f.calls.textures.length;
    r.resize(6144, 3457);
    assert.throws(() => r.render(null), {code: 'GPU_TARGET_BUDGET'});
    assert.equal(f.calls.textures.length, count);
  } finally { r.dispose(); drained(f); }
  for (const input of [{...options, target: {width: 6144, height: 3457}},
    {...options, forwardExposure: false},
    {...options, renderTarget: {...options.renderTarget, maxBytes: 256 * 1024 * 1024}}]) {
    await assert.rejects(make(studioFixture().f, input), {code: 'GPU_TARGET_BUDGET'});
  }
});

test('single-sample forward HDR can resize from the previous surface limit down to 4K', async () => {
  const {f} = studioFixture();
  // 6200 x 3500 is above the 6K display area but fits the old 256 MiB budget.
  const r = await make(f, {forwardExposure: true, target: {width: 6200, height: 3500}});
  try {
    r.render(null);
    r.resize(3840, 2160);
    r.render(null);
    assert.deepEqual(f.sceneFrames.map(({frame}) => [frame.colorView.texture.width,
      frame.colorView.texture.height, frame.colorView.texture.sampleCount]), [[6200, 3500, 1], [3840, 2160, 1]]);
    await r.whenIdle();
  } finally { r.dispose(); drained(f); }
});

test('HDR budget failure preserves the old image resources and can be retried at the old size', async () => {
  const f = fixture(), r = await make(f, {renderTarget: {maxBytes: 16 * 8 * 12}});
  r.render(null); const count = f.calls.textures.length;
  r.resize(32, 16);
  assert.throws(() => r.render(null), {code: 'GPU_TARGET_BUDGET'});
  assert.equal(f.calls.textures.length, count); assert.equal(r.failed, false);
  r.resize(16, 8); r.render(null); assert.equal(f.calls.submissions.length, 4);
  r.dispose(); drained(f);
});

test('invalid construction options fail without requesting a device or allocating resources', async () => {
  const f = fixture();
  for (const options of [{output: {toneMapping: 'invalid'}}, {output: {exposure: 65505}}, {output: {inputAlpha: 'straight'}},
    {renderTarget: {format: 'rgba8unorm-srgb'}}, {renderTarget: {sampleCount: 2}}, {renderTarget: {maxBytes: 0}},
    {target: {sampleCount: 4}}, {target: {depthFormat: 'depth32float'}}, {unknown: 1}])
    await assert.rejects(make(f, options));
  assert.equal(f.calls.textures.length, 0); assert.equal(f.calls.buffers.length, 0);
});

test('scene factory failure releases prepared output buffers and offscreen attachments', async () => {
  const f = fixture();
  await assert.rejects(createGpuHdrCanvasRenderer(f.canvas, () => { throw Error('source failed'); }, {device: f.device}), /source failed/);
  drained(f); assert.equal(f.unconfigured, 1);
});

test('cancellation during source initialization releases intermediates before a late source arrives', async () => {
  const f = fixture(), controller = new AbortController(); f.sourceControls.acquire = deferred();
  const building = make(f, {signal: controller.signal});
  await f.entry.promise; controller.abort();
  await assert.rejects(building, {code: 'GPU_CANVAS_ABORTED'});
  drained(f); assert.equal(f.factorySignal.aborted, true); assert.equal(f.sceneDisposed, 0);
  f.sourceControls.acquire.resolve(f.source);
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(f.sceneDisposed, 1); drained(f);
});

test('cancellation during native output compilation leaves no partially published owner', async () => {
  const f = fixture(), controller = new AbortController(), compiling = deferred();
  f.controls.compile = deferred();
  const original = f.device.createRenderPipelineAsync;
  f.device.createRenderPipelineAsync = d => { compiling.resolve(); return original(d); };
  const building = make(f, {signal: controller.signal}); await compiling.promise; controller.abort();
  await assert.rejects(building, {code: 'GPU_CANVAS_ABORTED'}); drained(f);
  f.controls.compile.resolve(); await new Promise(resolve => setImmediate(resolve));
  assert.equal(f.sceneDisposed, 0); drained(f);
});

test('disposed sessions stop pending prepare and retire each child exactly once', async () => {
  const f = fixture(), r = await make(f); f.sourceControls.prepare = deferred();
  const preparing = r.prepare();
  assert.throws(() => r.render(null), {code: 'GPU_CANVAS_REENTRANT'});
  r.dispose(); await assert.rejects(preparing);
  f.sourceControls.prepare.resolve(); await new Promise(resolve => setImmediate(resolve));
  r.dispose(); assert.equal(f.sceneDisposed, 1); drained(f);
});

for (const studio of [false, true]) test(`HDR passes keep the renderer queue position ${studio ? 'with' : 'without'} Studio bloom`, async () => {
  const {f} = studioFixture(), r = await make(f, studio ? {visualPreset: 'studio'} : {});
  try {
    r.render(null);
    const position = deferred();
    let calls = 0, shared;
    f.device.queue.onSubmittedWorkDone = () => { calls++; return position.promise; };
    const fence = {device: f.device, get done() { return shared ??= f.device.queue.onSubmittedWorkDone(); }};
    const idle = r.whenIdle(fence);
    position.resolve(); await idle;
    assert.equal(calls, 1, 'no pass should sample a later queue position');
    calls = 0;
    await r.whenIdle({device: {}, get done() { assert.fail('foreign device'); }});
    assert.ok(calls > 0);
    const failure = new Error('rejected HDR completion');
    await assert.rejects(r.whenIdle({device: f.device, done: Promise.reject(failure)}), error => error === failure);
  } finally { r.dispose(); }
});

test('a completed shared queue fence does not hide pending HDR output validation', async () => {
  const f = fixture(), r = await make(f), validation = deferred(), submit = f.device.queue.submit;
  f.device.queue.submit = commands => {
    submit(commands);
    if (f.calls.submissions.length === 2) f.controls.scopeError = validation.promise;
  };
  r.render(null);
  const idle = r.whenIdle({device: f.device, done: Promise.resolve()});
  await new Promise(resolve => setImmediate(resolve));
  validation.resolve({message: 'late output error'});
  await assert.rejects(idle, /late output error/);
  r.dispose(); drained(f);
});

test('device loss terminates all stages and ends a stalled idle wait', async () => {
  const f = fixture(), r = await make(f); r.render(null);
  f.controls.completion = deferred(); const idle = r.whenIdle();
  f.lost.resolve({message: 'lost'}); await assert.rejects(idle);
  assert.equal(r.failed, true); drained(f); assert.equal(f.sceneDisposed, 1);
  f.controls.completion.resolve();
});

test('native output submission failure tears down the composition rather than replaying the scene', async () => {
  const f = fixture(), r = await make(f), submit = f.device.queue.submit;
  f.device.queue.submit = commands => {
    if (f.calls.submissions.length === 1) throw Error('output submit failed');
    submit(commands);
  };
  assert.throws(() => r.render(null), /output submit/);
  assert.equal(f.sceneFrames.length, 1); assert.equal(r.failed, true);
  drained(f); assert.equal(f.sceneDisposed, 1);
});

test('native output validation errors remain visible at whenIdle', async () => {
  const f = fixture(), r = await make(f), submit = f.device.queue.submit;
  f.device.queue.submit = commands => { submit(commands); if (f.calls.submissions.length === 2) f.controls.scopeError = {message: 'output invalid'}; };
  r.render(null); await assert.rejects(r.whenIdle(), /output invalid/);
  drained(f);
});

test('synchronous abort in frame output getters releases only after the frame boundary exits', async () => {
  const f = fixture(), controller = new AbortController(), r = await make(f, {signal: controller.signal});
  assert.throws(() => r.render(null, {output: {get exposure() { controller.abort(); return 1; }}}));
  assert.equal(r.failed, true); drained(f); assert.equal(f.sceneDisposed, 1);
});

test('borrowed factories receive a lifecycle signal even without a caller AbortSignal', async () => {
  const f = fixture(), r = await make(f);
  assert.equal(f.factorySignal.aborted, false); r.dispose();
  assert.equal(f.factorySignal.aborted, true); assert.equal(f.sceneDisposed, 1);
});

test('depthless HDR can use rgba canvas presentation without extra attachments', async () => {
  const f = fixture(), r = await make(f, {target: {format: 'rgba8unorm'}, renderTarget: {depthFormat: null}});
  r.render(null); assert.equal(f.calls.textures.length, 1);
  assert.equal(f.sceneFrames[0].frame.depthView, undefined);
  assert.equal(f.calls.pipelines[0].fragment.targets[0].format, 'rgba8unorm-srgb');
  r.dispose(); drained(f);
});

test('HDR initialization uses scene readiness when an unrelated queue fence is pending', async () => {
  const f = fixture(), fence = deferred();
  let readyCalls = 0;
  f.source.whenReady = () => { readyCalls++; };
  f.source.whenIdle = () => fence.promise;
  const r = await make(f);
  assert.equal(readyCalls, 1);
  r.render(null);
  let idle = false;
  const draining = r.whenIdle().then(() => { idle = true; });
  await new Promise(resolve => setImmediate(resolve)); assert.equal(idle, false);
  fence.resolve(); await draining;
  r.dispose(); drained(f);
});

test('HDR conversion changes await previous output validation without draining the shared queue', async () => {
  const f = fixture(), r = await make(f), validation = deferred(), fence = deferred();
  const submit = f.device.queue.submit;
  f.device.queue.submit = commands => {
    submit(commands);
    if (f.calls.submissions.length === 2) f.controls.scopeError = validation.promise;
  };
  r.render(null);
  const firstUniform = f.calls.buffers[0], history = f.sceneFrames[0].frame.colorView.texture;
  let fences = 0, changed = false;
  f.device.queue.onSubmittedWorkDone = () => { fences++; return fence.promise; };
  const preparing = r.prepare({sourceOutput: true}).then(() => { changed = true; });
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(changed, false); assert.equal(firstUniform.destroyed, 0);
  validation.resolve(null); await preparing;
  assert.equal(fences, 0); assert.equal(firstUniform.destroyed, 1);
  r.render(null, {loadOp: 'load'}); assert.equal(f.sceneFrames[1].frame.colorView.texture, history);
  const draining = r.whenIdle(); assert.ok(fences > 0);
  fence.resolve(); await draining; r.dispose(); drained(f);
});

test('an invalid submitted HDR frame ends conversion replacement during stalled compilation', async () => {
  const f = fixture(), r = await make(f), validation = deferred(), compilation = deferred();
  const submit = f.device.queue.submit;
  f.device.queue.submit = commands => {
    submit(commands);
    if (f.calls.submissions.length === 2) f.controls.scopeError = validation.promise;
  };
  r.render(null);
  f.controls.compile = compilation;
  const changing = r.prepare({sourceOutput: true});
  validation.resolve({message: 'old output invalid'});
  await assert.rejects(changing, /old output invalid/);
  assert.equal(r.failed, true);
  compilation.resolve(); await new Promise(resolve => setImmediate(resolve));
  r.dispose(); drained(f);
});
