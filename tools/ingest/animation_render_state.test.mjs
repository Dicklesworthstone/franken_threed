import assert from 'node:assert/strict';
import test from 'node:test';
import {createGpuAnimationRenderer} from './animation_render.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';
const I=()=>[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1];
const frame=(draws,lighting)=>({colorView:{},depthView:{},viewProjection:I(),draws,lighting});
function geometry(d){return {vertexCount:3,vertexBuffer:d.createBuffer({size:120,usage:32}),worldMatrix:I(),whenIdle:async()=>{},
  vertexLayout:{arrayStride:40,stepMode:'vertex',attributes:[{shaderLocation:0,offset:0,format:'float32x3'},
    {shaderLocation:1,offset:12,format:'float32x3'}]}};}
for(const shading of ['unlit','phong'])for(const renderBundles of [false,true])
  test(`native material state survives bundles and reflection (${shading}/${renderBundles})`,async()=>{
    const d=geometryDevice(),r=await createGpuAnimationRenderer(d,{renderBundles,instancing:true}),g=geometry(d);
    const m=await r.addMesh(g,{shading,side:'back',depthWrite:false,depthCompare:'greater',colorWrite:false});
    const reflected=I();reflected[0]=-1;
    const lights={viewDirection:[0,0,1],lights:[{type:'directional'}]};
    r.render(frame([m,{mesh:m,worldMatrix:reflected}],lights));
    r.render(frame([m,{mesh:m,worldMatrix:reflected}],lights));
    const [a,b]=d.snapshots[0];
    assert.equal(a.pipeline.primitive.cullMode,'front');assert.equal(a.pipeline.primitive.frontFace,'ccw');
    assert.equal(b.pipeline.primitive.cullMode,'front');assert.equal(b.pipeline.primitive.frontFace,'cw');
    assert.equal(a.pipeline.depthStencil.depthCompare,'greater');assert.equal(a.pipeline.depthStencil.depthWriteEnabled,false);
    assert.equal(a.pipeline.fragment.targets[0].writeMask,0);assert.equal(r.drawCallCount,2);
    if(renderBundles)assert.equal(r.bundleDiagnostics.reuses,1);
    await r.whenIdle();r.dispose();
  });
test('transparent source materials can write depth; disabling the depth test suppresses writes',async()=>{
  const d=geometryDevice(),r=await createGpuAnimationRenderer(d),g=geometry(d);
  const a=await r.addMesh(g,{alphaMode:'BLEND',depthWrite:true});
  const b=await r.addMesh(g,{depthTest:false,depthWrite:true});
  const c=await r.addMesh(g,{side:'double'});
  r.render(frame([a,b,c]));const draws=d.snapshots[0];
  assert.equal(draws[0].pipeline.depthStencil.depthWriteEnabled,true);
  assert.ok(draws[0].pipeline.fragment.targets[0].blend);
  assert.equal(draws[1].pipeline.depthStencil.depthWriteEnabled,false);
  assert.equal(draws[1].pipeline.depthStencil.depthCompare,'always');
  assert.equal(draws[2].pipeline.primitive.cullMode,'none');await r.whenIdle();r.dispose();
});
test('render state admission rejects unsupported or conflicting values without allocation',async()=>{
  const d=geometryDevice(),r=await createGpuAnimationRenderer(d),g=geometry(d),n=d.buffers.length;
  for(const options of [{side:'both'},{side:null},{side:'front',doubleSided:true},{depthWrite:1},{depthTest:null},
    {depthCompare:'nearer'},{colorWrite:[]},{side:'double',doubleSided:false}])await assert.rejects(r.addMesh(g,options));
  assert.equal(d.buffers.length,n);assert.equal(d.pipelines.length,6);r.dispose();
});
test('r186 light mode packs source decay, accepts zero penumbra, and keeps Lambert out of glTF falloff',async()=>{
  const d=geometryDevice(),r=await createGpuAnimationRenderer(d,{threeLights:true}),m=await r.addMesh(geometry(d),{shading:'lambert'});
  r.render(frame([m],{cameraPosition:[0,0,5],lights:[{type:'point',position:[0,0,2],decay:0},
    {type:'spot',position:[0,0,2],decay:3,innerConeAngle:.5,outerConeAngle:.5}]}));
  const draw=d.snapshots[0][0],group=draw.groups.get(1).group,words=new Float32Array(draw.contents.get(group.entries[0].resource.buffer).buffer);
  assert.equal(words[22],0);assert.equal(words[38],3);assert.equal(words[36],words[37]);
  assert.match(draw.pipeline.fragment.module.code,/pow\(distance, light.cone.z\), 0.01/);
  assert.match(draw.pipeline.fragment.module.code,/window \* window/);
  const before=d.writes.length;
  for(const light of [{type:'ambient',decay:0},{type:'directional',decay:2},{type:'point',position:[0,0,1],decay:-1},
    {type:'spot',position:[0,0,1],decay:Infinity}])assert.throws(()=>r.render(frame([m],{cameraPosition:[0,0,5],lights:[light]})));
  assert.equal(d.writes.length,before);await r.whenIdle();r.dispose();
});
test('legacy light mode does not silently accept a requested source decay',async()=>{
  const d=geometryDevice(),r=await createGpuAnimationRenderer(d),m=await r.addMesh(geometry(d),{shading:'phong'});
  assert.throws(()=>r.render(frame([m],{cameraPosition:[0,0,5],lights:[{type:'point',position:[0,0,1],decay:2}]})));
  assert.equal(d.submissions.length,0);r.dispose();
});

test('comparison-only changes select all native depth functions without aliasing schedules',async()=>{
  const d=geometryDevice(),r=await createGpuAnimationRenderer(d,{renderBundles:true}),g=geometry(d);
  const modes=['never','always','less','less-equal','equal','greater-equal','greater','not-equal'];
  const meshes=[];for(const depthCompare of modes)meshes.push(await r.addMesh(g,{depthCompare}));
  r.render(frame(meshes));r.render(frame(meshes));
  assert.deepEqual(d.snapshots[0].map(s=>s.pipeline.depthStencil.depthCompare),modes);
  assert.equal(new Set(d.snapshots[0].map(s=>s.pipeline)).size,8);
  assert.equal(r.bundleDiagnostics.reuses,1);await r.whenIdle();r.dispose();
});

test('volume slices reach every MRT attachment in clear and geometry passes without changing depth attachments',async()=>{
  const d=geometryDevice();Object.assign(d.limits,{maxColorAttachments:8,maxColorAttachmentBytesPerSample:32});
  d.createRenderPipeline=descriptor=>({...descriptor,getBindGroupLayout:()=>({})});
  const r=await createGpuAnimationRenderer(d,{format:'rgba8unorm',colorFormats:['rgba8unorm','rgba16float']});
  const colorViews=[{},{}],depthView={};
  for(const depthSlice of [0,3])r.render({...frame([]),colorView:colorViews[0],colorViews,depthView,depthSlice,scissor:[0,0,4,4]});
  assert.equal(d.passes.length,4);
  for(const [index,pass] of d.passes.entries()){
    assert.deepEqual(pass.desc.colorAttachments.map(attachment=>attachment.depthSlice),Array(2).fill(index<2?0:3));
    assert.equal(pass.desc.depthStencilAttachment.view,depthView);
    assert.equal(Object.hasOwn(pass.desc.depthStencilAttachment,'depthSlice'),false);
  }
  await r.whenIdle();r.dispose();
});

test('invalid volume slices and multisampled volume attachments reject before GPU effects',async()=>{
  for(const sampleCount of [1,4]){
    const d=geometryDevice(),r=await createGpuAnimationRenderer(d,{sampleCount}),before=[d.buffers.length,d.writes.length,d.passes.length];
    for(const depthSlice of sampleCount===1?[-1,.5,NaN,0x100000000]:[0])
      assert.throws(()=>r.render({...frame([]),depthSlice}),{code:'ANIMATION_RENDER_ATTACHMENT'});
    assert.deepEqual([d.buffers.length,d.writes.length,d.passes.length],before);r.dispose();
  }
  const d=geometryDevice(),r=await createGpuAnimationRenderer(d);r.render(frame([]));
  assert.equal(Object.hasOwn(d.passes[0].desc.colorAttachments[0],'depthSlice'),false);await r.whenIdle();r.dispose();
});

async function maskedClearFixture(t, options = {}) {
  const device = geometryDevice(), encoder = device.createCommandEncoder;
  device.createRenderPipeline = descriptor => {
    const pipeline = {...descriptor, getBindGroupLayout: () => ({})};
    device.pipelines.push(pipeline); return pipeline;
  };
  device.createCommandEncoder = () => {
    const native = encoder();
    return {...native, beginRenderPass(descriptor) {
      const pass = native.beginRenderPass(descriptor), record = device.passes.at(-1);
      return {...pass, setViewport(...value) { record.viewport = value; }, setScissorRect(...value) { record.scissor = value; }};
    }};
  };
  const renderer = await createGpuAnimationRenderer(device, {depthFormat: 'depth24plus-stencil8', ...options});
  t.after(() => renderer.dispose());
  return {device, renderer, render: values => renderer.render({...frame([]), ...values})};
}

for (const sampleCount of [1, 4]) test(`partial stencil clears preserve other aspects and ignore the draw viewport (${sampleCount} samples)`, async t => {
  const f = await maskedClearFixture(t, {sampleCount}), viewport = [3, 4, 5, 6, 0, 1];
  const pipelines = [];
  for (const [mask, reference] of [[0x0f, 0xb6], [0xf0, 0x23], [0x0f, 0x48]]) {
    f.render({clearStencilMask: mask, clearStencil: reference, viewport});
    const [clear, main] = f.device.passes.slice(-2), draw = clear.draws[0];
    assert.equal(clear.viewport, undefined); assert.equal(clear.scissor, undefined, 'the prepass covers the attachment');
    assert.deepEqual(main.viewport, viewport);
    assert.equal(clear.desc.colorAttachments[0].loadOp, 'load');
    assert.equal(clear.desc.depthStencilAttachment.depthLoadOp, 'load');
    assert.equal(clear.desc.depthStencilAttachment.stencilLoadOp, 'load');
    assert.equal(main.desc.colorAttachments[0].loadOp, 'clear');
    assert.equal(main.desc.depthStencilAttachment.depthLoadOp, 'clear');
    assert.equal(main.desc.depthStencilAttachment.stencilLoadOp, 'load');
    assert.equal(draw.pipeline.fragment.targets[0].writeMask, 0);
    assert.equal(draw.pipeline.depthStencil.depthWriteEnabled, false);
    assert.equal(draw.pipeline.depthStencil.depthCompare, 'always');
    assert.equal(draw.pipeline.depthStencil.stencilWriteMask, mask);
    assert.equal(draw.pipeline.depthStencil.stencilFront.compare, 'always');
    assert.equal(draw.pipeline.depthStencil.stencilFront.passOp, 'replace');
    assert.deepEqual(draw.pipeline.depthStencil.stencilBack, draw.pipeline.depthStencil.stencilFront);
    assert.equal(draw.pipeline.multisample.count, sampleCount);
    assert.equal(draw.stencilReference, reference); pipelines.push(draw.pipeline);
  }
  assert.notEqual(pipelines[0], pipelines[1]); assert.equal(pipelines[0], pipelines[2], 'only mask changes require another fixed pipeline');
  const uniforms = f.device.buffers.filter(buffer => buffer.label.endsWith('/scissor-clear'));
  assert.equal(uniforms.length, 1, 'mask variants share one ordered uniform allocation');
  await f.renderer.whenIdle(); f.renderer.dispose(); assert.equal(uniforms[0].destroyed, true);
});

test('scissored partial stencil clears share color/depth clear coverage and retain empty rectangles', async t => {
  const f = await maskedClearFixture(t), scissor = [4, 5, 6, 7];
  f.render({clearStencilMask: 0xa5, clearStencil: 0x69, scissor, clearDepth: 0.25});
  const [clear, main] = f.device.passes, draw = clear.draws[0];
  assert.deepEqual(clear.scissor, scissor); assert.deepEqual(clear.viewport, [...scissor, 0, 1]);
  assert.equal(draw.pipeline.fragment.targets[0].writeMask, 15); assert.equal(draw.pipeline.depthStencil.depthWriteEnabled, true);
  assert.equal(draw.pipeline.depthStencil.stencilWriteMask, 0xa5); assert.equal(draw.stencilReference, 0x69);
  assert.equal(main.desc.colorAttachments[0].loadOp, 'load'); assert.equal(main.desc.depthStencilAttachment.depthLoadOp, 'load');
  assert.equal(main.desc.depthStencilAttachment.stencilLoadOp, 'load');
  f.render({clearStencilMask: 0xa5, scissor: [4, 5, 0, 7]});
  assert.equal(f.device.passes.at(-2).draws.length, 0, 'empty scissors do not clear any samples');
  assert.equal(f.device.passes.at(-1).desc.depthStencilAttachment.stencilLoadOp, 'load');
  await f.renderer.whenIdle();
});

test('native whole-attachment clear policy keeps partial masks independent of later scissors', async t => {
  const f = await maskedClearFixture(t), scissor = [4, 5, 6, 7];
  f.render({clearStencilMask: 0x5a, clearStencil: 0x61, clearAttachmentsBeforeScissor: true, scissor});
  const [clear, main] = f.device.passes;
  assert.equal(clear.scissor, undefined); assert.equal(clear.viewport, undefined);
  assert.deepEqual(main.scissor, scissor);
  assert.equal(main.desc.colorAttachments[0].loadOp, 'clear'); assert.equal(main.desc.depthStencilAttachment.depthLoadOp, 'clear');
  assert.equal(main.desc.depthStencilAttachment.stencilLoadOp, 'load'); await f.renderer.whenIdle();
});

test('zero stencil write masks keep every stored bit without introducing an empty clear draw', async t => {
  const f = await maskedClearFixture(t);
  for (const scissor of [null, [2, 3, 4, 5]]) {
    const count = f.device.passes.length;
    f.render({loadOp: 'load', depthLoadOp: 'load', stencilLoadOp: 'clear', clearStencilMask: 0, scissor});
    assert.equal(f.device.passes.length, count + 1); assert.equal(f.device.passes.at(-1).draws.length, 0);
    assert.equal(f.device.passes.at(-1).desc.depthStencilAttachment.stencilLoadOp, 'load');
  }
  assert.equal(f.device.buffers.some(buffer => buffer.label.endsWith('/scissor-clear')), false); await f.renderer.whenIdle();
});

test('invalid stencil clear masks and attachment mismatches fail before GPU effects', async t => {
  const f = await maskedClearFixture(t), before = [f.device.buffers.length, f.device.writes.length, f.device.passes.length];
  for (const clearStencilMask of [-1, 256, 0.5, NaN, Infinity]) assert.throws(() => f.render({clearStencilMask}));
  assert.deepEqual([f.device.buffers.length, f.device.writes.length, f.device.passes.length], before);
  const plain = await maskedClearFixture(t, {depthFormat: 'depth24plus'});
  assert.throws(() => plain.render({clearStencilMask: 0x0f}), {code: 'ANIMATION_RENDER_ATTACHMENT'});
  assert.equal(plain.device.passes.length, 0);
});
