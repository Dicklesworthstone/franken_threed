import assert from "node:assert/strict";
import test from "node:test";
import { createGpuAnimationRenderer } from "./animation_render.mjs";
import { createSurfaceLight } from "./gpu_surface_light.mjs";

const identity = () => [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
const deferred = () => {
  let resolve, reject;
  const promise = new Promise((a, b) => {
    resolve = a;
    reject = b;
  });
  return { promise, resolve, reject };
};
const code = (expected) => (error) => error.code === expected;
function gpu(overrides = {}) {
  return {
    vertexBuffer: { name: "deformed-vertices" },
    vertexCount: 3,
    worldMatrix: new Float64Array(identity()),
    vertexLayout: {
      arrayStride: 40,
      stepMode: "vertex",
      attributes: [{ shaderLocation: 0, offset: 0, format: "float32x3" }],
    },
    version: 0,
    poseVersion: 0,
    disposed: false,
    failed: false,
    whenIdle: async () => {},
    ...overrides,
  };
}
function deviceSpy() {
  const loss = deferred(),
    buffers = [],
    pipelines = [],
    passes = [],
    writes = [],
    submissions = [],
    scopes = [];
  const device = {
    loss,
    buffers,
    pipelines,
    passes,
    writes,
    submissions,
    scopes,
    lost: loss.promise,
    limits: {
      minUniformBufferOffsetAlignment: 256,
      maxBufferSize: 64 * 1024 * 1024,
      maxUniformBufferBindingSize: 65536,
      maxDynamicUniformBuffersPerPipelineLayout: 8,
      maxBindGroups: 4,
      maxUniformBuffersPerShaderStage: 12,
      maxVertexBuffers: 8,
      maxVertexAttributes: 16,
      maxVertexBufferArrayStride: 2048,
      maxSamplersPerShaderStage: 16,
      maxSampledTexturesPerShaderStage: 16,
    },
    pushErrorScope(filter) {
      scopes.push(filter);
    },
    popErrorScope() {
      assert.ok(scopes.pop());
      return Promise.resolve(null);
    },
    createBuffer(descriptor) {
      const data = new ArrayBuffer(descriptor.size),
        buffer = {
          ...descriptor,
          data,
          destroyed: false,
          getMappedRange() {
            assert.equal(this.mappedAtCreation, true);
            return data;
          },
          unmap() {
            this.mappedAtCreation = false;
          },
          destroy() {
            this.destroyed = true;
          },
        };
      buffers.push(buffer);
      return buffer;
    },
    createBindGroupLayout: (descriptor) => descriptor,
    createPipelineLayout: (descriptor) => descriptor,
    createBindGroup: (descriptor) => descriptor,
    createShaderModule: (descriptor) => descriptor,
    createRenderPipelineAsync(descriptor) {
      assert.equal(scopes.length, 2);
      pipelines.push(descriptor);
      return Promise.resolve(descriptor);
    },
    createRenderPipeline(descriptor) {
      return {...descriptor, getBindGroupLayout: () => ({})};
    },
    createCommandEncoder() {
      const encoded = [];
      return {
        beginRenderPass(descriptor) {
          const pass = { descriptor, draws: [], viewport: null, scissor: null };
          let pipeline, uniform, vertex, index, surface, texture;
          const groups = new Map();
          passes.push(pass);
          encoded.push(pass);
          return {
            setPipeline(p) {
              pipeline = p;
            },
            setBindGroup(slot, group, offsets = []) {
              if (slot === 0) uniform = { group, offset: offsets[0] };
              else {
                groups.set(slot, group);
                if (group.entries.length === 2) texture = group;
              }
            },
            setVertexBuffer(slot, buffer) {
              if (slot === 0) vertex = buffer;
              else surface = buffer;
            },
            setIndexBuffer(buffer, format) {
              index = { buffer, format };
            },
            draw(...args) {
              pass.draws.push({
                args,
                indexed: false,
                pipeline,
                uniform,
                vertex,
                surface,
                texture,
                groups: new Map(groups),
              });
            },
            drawIndexed(...args) {
              pass.draws.push({
                args,
                indexed: true,
                pipeline,
                uniform,
                vertex,
                index,
                surface,
                texture,
                groups: new Map(groups),
              });
            },
            setViewport(...values) {
              pass.viewport = values;
            },
            setScissorRect(...values) {
              pass.scissor = values;
            },
            setStencilReference(value) {
              (pass.stencilReferences ??= []).push(value);
            },
            end() {
              pass.ended = true;
            },
          };
        },
        finish() {
          return encoded;
        },
      };
    },
    queue: {
      writeBuffer(buffer, offset, data, dataOffset = 0, size = data.length - dataOffset) {
        const bytes = data.BYTES_PER_ELEMENT ?? 1;
        const input = new Uint8Array(
          data.buffer,
          data.byteOffset + dataOffset * bytes,
          size * bytes,
        );
        writes.push({ buffer, offset, bytes: input.slice() });
        new Uint8Array(buffer.data, offset, input.length).set(input);
      },
      submit(commands) {
        for (const passes of commands)
          for (const pass of passes)
            for (const draw of pass.draws) {
              const buffer = draw.uniform.group.entries[0].resource.buffer;
              if (draw.uniform.offset === undefined || buffer.data.byteLength < draw.uniform.offset + 256) continue; // scissor-clear info
              draw.snapshot = new Float32Array(buffer.data, draw.uniform.offset, 64).slice();
              for (const group of draw.groups.values())
                if (group.entries[0]?.resource?.buffer) {
                  draw.lights = new Float32Array(group.entries[0].resource.buffer.data).slice();
                }
            }
        submissions.push(commands);
      },
      onSubmittedWorkDone: () => Promise.resolve(),
    },
  };
  return device;
}
const frame = (draws, overrides = {}) => ({
  colorView: { color: true },
  depthView: { depth: true },
  viewProjection: identity(),
  draws,
  ...overrides,
});

for (const visualQuality of [null, {forwardStudio: true}])
test(`deferred plain pipelines share first use and retry an unpublished variant (${visualQuality ? "Studio" : "parity"})`, async t => {
  const d = deviceSpy(), create = d.createRenderPipelineAsync;
  const r = await createGpuAnimationRenderer(d, {deferDrawArena: true, visualQuality});
  t.after(() => r.dispose());
  r.render(frame([]));
  assert.equal(d.buffers.length, 0);
  assert.equal(d.pipelines.length, 0);
  const failure = deferred();
  d.createRenderPipelineAsync = desc => {
    const pipeline = create(desc);
    return d.pipelines.length === 1 ? failure.promise : pipeline;
  };
  const waiting = [r.addMesh(gpu()), r.addMesh(gpu())];
  assert.equal(d.buffers.length, 1);
  assert.equal(d.pipelines.length, 6);
  failure.reject(new Error("first pipeline failed"));
  await Promise.all(waiting.map(p => assert.rejects(p, /first pipeline failed/)));
  assert.equal(r.meshCount, 0);
  const [a, b] = await Promise.all([r.addMesh(gpu()), r.addMesh(gpu(), {indices: [0, 1, 2]})]);
  assert.equal(d.pipelines.length, 12);
  r.render(frame([{mesh: a}, {mesh: b}]));
  await r.whenIdle();
  assert.deepEqual(d.passes.map(p => p.draws.length), [0, 2]);
  assert.equal(d.scopes.length, 0);
});

test("builds reusable pipelines and aligned bounded uniform storage without browser globals", async () => {
  const d = deviceSpy(),
    r = await createGpuAnimationRenderer(d, { maxDraws: 3 });
  assert.equal(d.buffers[0].size, 768);
  assert.equal(d.buffers[0].usage, 72);
  assert.equal(d.pipelines.length, 6);
  assert.equal(d.scopes.length, 0);
  assert.equal(r.version, 0);
  assert.equal(r.meshCount, 0);
  for (const p of d.pipelines) {
    assert.equal(p.vertex.buffers[0].arrayStride, 40);
    assert.equal(p.vertex.buffers[0].attributes.length, 1);
    assert.equal(p.depthStencil.depthWriteEnabled, !p.fragment.targets[0].blend);
    assert.equal(p.layout.bindGroupLayouts[0].entries[0].buffer.hasDynamicOffset, true);
    assert.equal(p.layout.bindGroupLayouts[0].entries[0].buffer.minBindingSize, 256);
  }
  r.dispose();
  assert.ok(d.buffers.every((b) => b.destroyed));
});

test("per-draw matrix/color snapshots preserve red A and blue B in one submission", async () => {
  const d = deviceSpy(),
    r = await createGpuAnimationRenderer(d),
    g = gpu(),
    mesh = await r.addMesh(g);
  const a = identity(),
    b = identity();
  a[12] = -0.5;
  b[12] = 0.5;
  r.render(
    frame([
      { mesh, worldMatrix: a, baseColor: [1, 0, 0, 1] },
      { mesh, worldMatrix: b, baseColor: [0, 0, 1, 1] },
    ]),
  );
  await r.whenIdle();
  const draws = d.passes[0].draws;
  assert.deepEqual(
    draws.map((x) => x.uniform.offset),
    [0, 256],
  );
  assert.equal(draws[0].snapshot[12], -0.5);
  assert.equal(draws[1].snapshot[12], 0.5);
  assert.deepEqual([...draws[0].snapshot.slice(16, 20)], [1, 0, 0, 1]);
  assert.deepEqual([...draws[1].snapshot.slice(16, 20)], [0, 0, 1, 1]);
  assert.equal(d.writes.length, 1);
  assert.equal(d.writes[0].bytes.length, 512);
  assert.equal(r.drawCount, 2);
  assert.equal(r.version, 1);
  r.render(frame([{ mesh, baseColor: [0, 1, 0, 1] }]));
  assert.deepEqual([...draws[0].snapshot.slice(16, 20)], [1, 0, 0, 1]);
  assert.equal(d.buffers.length, 1, "No buffers allocated during frames");
  r.dispose();
  assert.equal(g.disposed, false);
});

test("uploads/pads small index arrays and selects uint32 without truncation", async () => {
  const d = deviceSpy(),
    r = await createGpuAnimationRenderer(d),
    source = new Uint8Array([0, 1, 2]);
  const mesh = await r.addMesh(gpu(), { indices: source });
  source.fill(2);
  assert.equal(mesh.indexCount, 3);
  assert.equal(d.buffers[1].size, 8);
  assert.equal(d.buffers[1].usage, 16);
  assert.deepEqual([...new Uint16Array(d.buffers[1].data)], [0, 1, 2, 0]);
  r.render(frame([{ mesh, first: 1, count: 2 }]));
  const draw = d.passes[0].draws[0];
  assert.equal(draw.index.format, "uint16");
  assert.deepEqual(draw.args, [2, 1, 1, 0, 0]);
  const big = await r.addMesh(gpu({ vertexCount: 70000 }), { indices: [0, 65536, 69999] });
  r.render(frame([big]));
  assert.equal(d.passes[1].draws[0].index.format, "uint32");
  assert.deepEqual([...new Uint32Array(d.buffers[2].data)], [0, 65536, 69999]);
  r.dispose();
});

test("nonindexed ranges and reflected/double-sided winding are explicit", async () => {
  const d = deviceSpy(),
    r = await createGpuAnimationRenderer(d),
    g = gpu({ vertexCount: 6 });
  const mesh = await r.addMesh(g),
    two = await r.addMesh(g, { doubleSided: true }),
    reflected = identity();
  reflected[0] = -1;
  r.render(
    frame([
      { mesh, first: 3, count: 3 },
      { mesh, worldMatrix: reflected },
      { mesh: two, worldMatrix: reflected },
    ]),
  );
  const draws = d.passes[0].draws;
  assert.deepEqual(draws[0].args, [3, 1, 3, 0]);
  assert.equal(draws[0].indexed, false);
  assert.equal(draws[0].pipeline.primitive.frontFace, "ccw");
  assert.equal(draws[1].pipeline.primitive.frontFace, "cw");
  assert.equal(draws[2].pipeline.primitive.cullMode, "none");
  r.dispose();
});

test("prepared depth pipelines select reflected and flipped sides for each use", async t => {
  const d = deviceSpy(), r = await createGpuAnimationRenderer(d, {format: null, deferDrawArena: true});
  t.after(() => r.dispose());
  const g = gpu(), a = await r.addMesh(g), b = await r.addMesh(g);
  const two = await r.addMesh(g, {doubleSided: true});
  const reflected = identity();
  reflected[0] = -1;
  const count = d.pipelines.length;
  const draw = draws => {
    r.render({depthView: {}, viewProjection: identity(), draws});
    return d.passes.at(-1).draws.map(d => d.pipeline);
  };
  const [normal, flipped, mirror, both, uncull] = draw([a, {mesh: b, flipShadowSide: true},
    {mesh: a, worldMatrix: reflected}, {mesh: b, worldMatrix: reflected, flipShadowSide: true},
    {mesh: two, flipShadowSide: true}]);
  assert.equal(normal.primitive.frontFace, "ccw");
  assert.equal(flipped.primitive.frontFace, "cw");
  assert.equal(mirror, flipped);
  assert.equal(both, normal);
  assert.equal(uncull.primitive.cullMode, "none");
  a.dispose();
  const next = draw([{mesh: two, worldMatrix: reflected}, b, {mesh: b, flipShadowSide: true}]);
  assert.equal(next[0], uncull);
  assert.equal(next[1], normal);
  assert.equal(next[2], flipped);
  assert.equal(d.pipelines.length, count);
  await r.whenIdle();
});

test("opaque, alpha-mask and straight-alpha blend use correct uniforms and depth state", async () => {
  const d = deviceSpy(),
    r = await createGpuAnimationRenderer(d),
    g = gpu();
  const opaque = await r.addMesh(g, { baseColor: [0.5, 0.5, 0.5, 0.2] });
  const mask = await r.addMesh(g, { alphaMode: "MASK", alphaCutoff: 0.25 });
  const blend = await r.addMesh(g, { alphaMode: "BLEND" });
  r.render(frame([opaque, mask, blend]));
  const [a, b, c] = d.passes[0].draws;
  assert.equal(a.snapshot[20], -1);
  assert.equal(a.snapshot[21], 0);
  assert.equal(a.pipeline.depthStencil.depthWriteEnabled, true);
  assert.equal(b.snapshot[20], 0.25);
  assert.equal(b.snapshot[21], 0);
  assert.equal(b.pipeline.depthStencil.depthWriteEnabled, true);
  assert.equal(c.snapshot[21], 1);
  assert.equal(c.pipeline.depthStencil.depthWriteEnabled, false);
  assert.equal(c.pipeline.fragment.targets[0].blend.color.srcFactor, "src-alpha");
  assert.equal(c.pipeline.fragment.targets[0].blend.alpha.srcFactor, "one");
  r.dispose();
});

test("multi-sample render targets, load preservation, viewport and scissor stay caller owned", async () => {
  const d = deviceSpy(),
    r = await createGpuAnimationRenderer(d, { sampleCount: 4, format: "bgra8unorm-srgb" }),
    mesh = await r.addMesh(gpu());
  const colorView = {},
    depthView = {},
    resolveTarget = {};
  r.render(
    frame([mesh], {
      colorView,
      depthView,
      resolveTarget,
      loadOp: "load",
      depthLoadOp: "load",
      viewport: [1, 2, 30, 40, 0, 1],
      scissor: [1, 2, 20, 30],
    }),
  );
  const p = d.passes[0];
  assert.equal(p.descriptor.colorAttachments[0].view, colorView);
  assert.equal(p.descriptor.colorAttachments[0].resolveTarget, resolveTarget);
  assert.equal(p.descriptor.colorAttachments[0].loadOp, "load");
  assert.equal(p.descriptor.depthStencilAttachment.depthLoadOp, "load");
  assert.deepEqual(p.viewport, [1, 2, 30, 40, 0, 1]);
  assert.deepEqual(p.scissor, [1, 2, 20, 30]);
  assert.equal(d.pipelines[0].multisample.count, 4);
  r.dispose();
  assert.deepEqual(colorView, {});
  assert.deepEqual(depthView, {});
});

test("scissored clears follow GL: only the scissor rectangle is cleared", async () => {
  const d = deviceSpy(),
    r = await createGpuAnimationRenderer(d, {}),
    mesh = await r.addMesh(gpu());
  r.render(frame([mesh], {loadOp: "clear", depthLoadOp: "clear", clearColor: [0.1, 0.2, 0.3, 1], scissor: [4, 5, 6, 7]}));
  const [clearPass, main] = d.passes;
  // A load-op clear would wipe the whole attachment; GL clears honor the scissor.
  assert.equal(clearPass.descriptor.colorAttachments[0].loadOp, "load");
  assert.deepEqual(clearPass.viewport.slice(0, 4), [4, 5, 6, 7]);
  assert.deepEqual(clearPass.scissor, [4, 5, 6, 7]);
  assert.equal(clearPass.draws.length, 1);
  assert.match(clearPass.draws[0].pipeline.fragment.module.code, /@builtin\(frag_depth\)/);
  assert.equal(main.descriptor.colorAttachments[0].loadOp, "load");
  assert.equal(main.descriptor.depthStencilAttachment.depthLoadOp, "load");
  r.render(frame([mesh], {loadOp: "clear", depthLoadOp: "clear"}));
  assert.equal(d.passes.at(-1).descriptor.colorAttachments[0].loadOp, "clear", "no scissor: an ordinary clear");
  r.dispose();
});

test("multiple attachments retain independent clears, MSAA resolves and single-output write masks", async () => {
  const d = deviceSpy(); Object.assign(d.limits, {maxColorAttachments: 8, maxColorAttachmentBytesPerSample: 32});
  const formats = ["rgba8unorm", "rgba16float"], colorViews = [{color: 0}, {color: 1}], resolveTargets = [{resolve: 0}, {resolve: 1}];
  const r = await createGpuAnimationRenderer(d, {colorFormats: formats, sampleCount: 4});
  const mesh = await r.addMesh(gpu());
  r.render(frame([mesh], {colorView: colorViews[0], colorViews, resolveTarget: resolveTargets[0], resolveTargets,
    clearColors: [[.25, .5, .75, 1], [-1, 2, 3, 4]]}));
  const attachments = d.passes[0].descriptor.colorAttachments;
  assert.deepEqual(attachments.map(value => value.view), colorViews);
  assert.deepEqual(attachments.map(value => value.resolveTarget), resolveTargets);
  assert.deepEqual(attachments.map(value => value.clearValue), [{r: .25, g: .5, b: .75, a: 1}, {r: -1, g: 2, b: 3, a: 4}]);
  assert.ok(d.pipelines.every(value => value.fragment.targets.length === 2 && value.fragment.targets[1].writeMask === 0));
  formats[1] = "r32float"; assert.deepEqual(r.colorFormats, ["rgba8unorm", "rgba16float"]);
  await r.whenIdle(); r.dispose();
});

test("scissored MRT clears write every attachment and preserve each submitted clear version", async () => {
  const d = deviceSpy(); Object.assign(d.limits, {maxColorAttachments: 8, maxColorAttachmentBytesPerSample: 32});
  const r = await createGpuAnimationRenderer(d, {colorFormats: ["rgba8unorm", "rgba16float"]}), colorViews = [{}, {}];
  for (const phase of [1, 2]) r.render(frame([], {colorView: colorViews[0], colorViews,
    clearColors: [[phase, .25, .5, 1], Float32Array.of(.75, phase, -.125, 0)], clearDepth: phase / 4, scissor: [4, 5, 6, 7]}));
  const clears = d.passes.filter(value => value.descriptor.label.endsWith("/scissor-clear"));
  assert.equal(clears.length, 2); assert.equal(d.submissions.length, 2);
  for (const clear of clears) {
    assert.deepEqual(clear.descriptor.colorAttachments.map(value => value.view), colorViews);
    assert.ok(clear.descriptor.colorAttachments.every(value => value.loadOp === "load"));
    assert.deepEqual(clear.scissor, [4, 5, 6, 7]);
    assert.match(clear.draws[0].pipeline.fragment.module.code, /@location\(1\) color1/);
    assert.ok(clear.draws[0].pipeline.fragment.targets.every(value => value.writeMask === 15));
  }
  const writes = d.writes.filter(value => value.buffer.label.endsWith("/scissor-clear"));
  assert.deepEqual(writes.map(value => [...new Float32Array(value.bytes.buffer)]),
    [[1, .25, .5, 1, .75, 1, -.125, 0, .25, 0, 0, 0], [2, .25, .5, 1, .75, 2, -.125, 0, .5, 0, 0, 0]]);
  await r.whenIdle(); r.dispose();
});

test("opaque MRT completion follows the presentation submit and propagates its failure", async () => {
  const d = deviceSpy();
  Object.assign(d.limits, {maxColorAttachments: 8, maxColorAttachmentBytesPerSample: 64});
  const r = await createGpuAnimationRenderer(d, {
    colorFormats: Array(5).fill("rgba8unorm"), mrtGbuffer: {mode: "core", deferredIndirect: false},
  });
  const colorViews = Array.from({length: 5}, () => ({}));
  const input = frame([], {colorView: colorViews[0], colorViews});
  const done = deferred();
  let pending, settled = false;
  r.render(input, encoder => { pending = encoder; return done.promise; });
  const idle = r.whenIdle().then(() => { settled = true; });
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(settled, false);
  assert.equal(d.submissions.length, 0);
  d.queue.submit([pending.finish()]);
  done.resolve();
  await idle;
  assert.equal(settled, true);
  const failure = new Error("presentation failed");
  r.render(input, () => Promise.reject(failure));
  await assert.rejects(r.whenIdle(), error => error === failure);
  assert.equal(r.failed, true);
  assert.equal(d.submissions.length, 1);
  r.dispose();
});

test("MRT attachment shape and device limits reject before frame writes or submissions", async () => {
  const d = deviceSpy(); Object.assign(d.limits, {maxColorAttachments: 2, maxColorAttachmentBytesPerSample: 16});
  await assert.rejects(createGpuAnimationRenderer(d, {colorFormats: ["rgba8unorm", "rgba16float", "rgba8unorm"]}), code("GPU_TARGET_LIMIT"));
  assert.equal(d.buffers.length, 0); assert.equal(d.pipelines.length, 0);
  const r = await createGpuAnimationRenderer(d, {colorFormats: ["rgba8unorm", "rgba16float"]}), colorViews = [{}, {}];
  const pipelines = d.pipelines.length;
  await assert.rejects(r.addMesh(gpu(), {program: {vertex: "// ESSL", fragment: "// ESSL"}}), code("ANIMATION_RENDER_OPTIONS"));
  assert.equal(d.pipelines.length, pipelines);
  for (const options of [{colorViews: {}}, {colorViews: [{}]}, {colorViews, colorView: {}},
    {colorViews, clearColors: [[0, 0, 0, 1]]}, {colorViews, resolveTargets: [{}, {}]}])
    assert.throws(() => r.render(frame([], {colorView: null, ...options})), code("ANIMATION_RENDER_ATTACHMENT"));
  assert.equal(d.writes.length, 0); assert.equal(d.submissions.length, 0); r.dispose();
});

test("clear-only submissions and explicit no-depth mode require no geometry", async () => {
  const d = deviceSpy(),
    r = await createGpuAnimationRenderer(d, { depthFormat: null });
  r.render(frame([], { depthView: null, clearColor: [0.25, 0.5, 0.75, 1] }));
  await r.whenIdle();
  assert.equal(d.writes.length, 0);
  assert.equal(d.submissions.length, 1);
  assert.equal(d.passes[0].descriptor.depthStencilAttachment, undefined);
  assert.deepEqual(d.passes[0].descriptor.colorAttachments[0].clearValue, {
    r: 0.25,
    g: 0.5,
    b: 0.75,
    a: 1,
  });
  assert.throws(() => r.render(frame([])), code("ANIMATION_RENDER_ATTACHMENT"));
  r.render(frame([], {depthView: null, clearColor: [0.5, 0.25, 0.125, 1], scissor: [1, 2, 8, 9]}));
  await r.whenIdle();
  const clearPass = d.passes[1], clear = clearPass.draws[0].pipeline;
  assert.equal(clearPass.descriptor.depthStencilAttachment, undefined);
  assert.equal(clear.depthStencil, undefined);
  assert.doesNotMatch(clear.fragment.module.code, /frag_depth|info\.depth\.x/,
    "a depthless PMREM target must not use a shader that writes fragment depth");
  assert.deepEqual(clearPass.viewport.slice(0, 4), [1, 2, 8, 9]);
  assert.deepEqual(clearPass.scissor, [1, 2, 8, 9]);
  assert.equal(clear.fragment.targets[0].writeMask, 0xf);
  r.dispose();
});

test("bad final draw and invalid frame values cause no GPU effects or partial publication", async () => {
  const d = deviceSpy(),
    r = await createGpuAnimationRenderer(d, { maxDraws: 2 }),
    mesh = await r.addMesh(gpu());
  const bad = identity();
  bad[0] = NaN;
  const overflow = identity();
  overflow[0] = 1e300;
  for (const input of [
    frame([mesh, { mesh, worldMatrix: bad }]),
    frame([{ mesh, worldMatrix: overflow }]),
    frame([{ mesh, count: 4 }]),
    frame([mesh], { clearColor: [0, 0, 0, 2] }),
    frame([mesh], { resolveTarget: {} }),
    frame([mesh], { depthView: null }),
    frame([mesh, mesh, mesh]),
    frame([mesh], { viewport: [0, 0, -1, 1, 0, 1] }),
    frame([mesh], { scissor: [0, 0, 1.5, 2] }),
  ]) {
    assert.throws(() => r.render(input));
    assert.equal(d.writes.length, 0);
    assert.equal(d.submissions.length, 0);
    assert.equal(d.passes.length, 0);
    assert.equal(r.version, 0);
  }
  r.render(frame([mesh]));
  await r.whenIdle();
  assert.equal(r.version, 1);
  r.dispose();
});

test("index validation, material admissions and allocation budgets reject before GPU allocations", async () => {
  const d = deviceSpy(),
    r = await createGpuAnimationRenderer(d, { maxDraws: 1, maxBytes: 264 });
  const g = gpu();
  for (const options of [
    { indices: [0, 1, 3] },
    { indices: [0, -1, 2] },
    { indices: [0, 0.5, 2] },
    { indices: [] },
    { baseColor: [1, 1, 1, 2] },
    { map: {} },
    { metalness: 1 },
    { alphaMode: "bad" },
    { doubleSided: 1 },
    { indices: [0, 1, 2, 0, 1, 2] },
  ]) {
    await assert.rejects(r.addMesh(g, options));
    assert.equal(d.buffers.length, 1);
    assert.equal(r.meshCount, 0);
  }
  const a = await r.addMesh(g, { indices: [0, 1, 2] });
  await assert.rejects(r.addMesh(g, { indices: [0, 1, 2] }), code("ANIMATION_RENDER_LIMIT"));
  a.dispose();
  assert.equal(d.buffers[1].destroyed, true);
  const b = await r.addMesh(g, { indices: [0, 1, 2] });
  assert.equal(b.disposed, false);
  r.dispose();
});

test("material data is snapshotted and camera/world matrix multiplication is column-major", async () => {
  const d = deviceSpy(),
    r = await createGpuAnimationRenderer(d),
    g = gpu(),
    rgba = [0.25, 0.5, 0.75, 1],
    mesh = await r.addMesh(g, { baseColor: rgba });
  rgba.fill(0);
  g.worldMatrix[12] = 2;
  g.worldMatrix[13] = 3;
  const vp = identity();
  vp[0] = 4;
  vp[5] = 5;
  vp[14] = 6;
  r.render(frame([mesh], { viewProjection: vp }));
  const u = d.passes[0].draws[0].snapshot;
  assert.deepEqual([...u.slice(12, 16)], [8, 15, 6, 1]);
  assert.deepEqual([...u.slice(16, 20)], [0.25, 0.5, 0.75, 1]);
  r.dispose();
});

test("foreign, disposed and failed borrowed meshes are not submitted", async () => {
  const d = deviceSpy(),
    r = await createGpuAnimationRenderer(d),
    other = await createGpuAnimationRenderer(d),
    g = gpu();
  const a = await r.addMesh(g),
    b = await other.addMesh(g);
  assert.throws(() => r.render(frame([{ mesh: b }])), code("ANIMATION_RENDER_MESH"));
  g.failed = true;
  assert.throws(() => r.render(frame([a])), code("ANIMATION_RENDER_GEOMETRY"));
  g.failed = false;
  a.dispose();
  a.dispose();
  assert.equal(r.meshCount, 0);
  assert.equal(g.disposed, false);
  assert.throws(() => r.render(frame([a])), code("ANIMATION_RENDER_MESH"));
  r.dispose();
  r.dispose();
  assert.throws(() => r.render(frame([])), code("ANIMATION_RENDER_DISPOSED"));
  await assert.rejects(r.addMesh(g), code("ANIMATION_RENDER_DISPOSED"));
  other.dispose();
});

test("reentrant frame getters cannot dispose or submit during snapshotting", async () => {
  const d = deviceSpy(),
    r = await createGpuAnimationRenderer(d),
    mesh = await r.addMesh(gpu());
  const draw = {
    mesh,
    get worldMatrix() {
      r.dispose();
      return identity();
    },
  };
  assert.throws(() => r.render(frame([draw])), code("ANIMATION_RENDER_REENTRANT"));
  assert.equal(r.disposed, false);
  assert.equal(d.submissions.length, 0);
  r.render(frame([mesh]));
  r.dispose();
});

for (const phase of ["init", "submit"]) for (const reported of ["validation", "out-of-memory"])
test(`${phase} rejects a known ${reported} error while the sibling scope is pending`, async t => {
  const d = deviceSpy(), stalled = deferred();
  const renderer = phase === "submit" ? await createGpuAnimationRenderer(d) : null;
  const mesh = renderer && await renderer.addMesh(gpu());
  t.after(() => { stalled.resolve(null); renderer?.dispose(); });
  d.popErrorScope = () => d.scopes.pop() === reported ?
    Promise.resolve({message: "refused " + phase}) : stalled.promise;
  if (renderer) renderer.render(frame([mesh]));
  const pending = renderer ? renderer.whenIdle() : createGpuAnimationRenderer(d);
  assert.deepEqual(d.scopes, []);
  const error = await Promise.race([pending.catch(e => e), new Promise(resolve => setImmediate(resolve))]);
  assert.equal(error?.code, "ANIMATION_RENDER_DEVICE");
  assert.ok(error.message.includes("refused " + phase));
  assert.equal(d.submissions.length, renderer ? 1 : 0);
  if (renderer) {
    assert.equal(renderer.failed, true);
    assert.throws(() => renderer.render(frame([mesh])), e => e === error);
  } else {
    assert.ok(d.buffers.length > 0 && d.buffers.every(b => b.destroyed));
  }
  stalled.reject(new Error("late scope rejection"));
  await assert.rejects(pending, e => e === error);
});

test("renderer setup preserves a synchronous creation error while scope reports stall", async t => {
  const d = deviceSpy(), stalled = deferred(), failure = new Error("creation failed");
  t.after(() => stalled.resolve(null));
  d.createShaderModule = () => { throw failure; };
  d.popErrorScope = () => { d.scopes.pop(); return stalled.promise; };
  const pending = createGpuAnimationRenderer(d).catch(e => e);
  assert.equal(await Promise.race([pending, new Promise(resolve => setImmediate(resolve))]), failure);
  assert.deepEqual(d.scopes, []);
  assert.ok(d.buffers.every(b => b.destroyed));
  stalled.reject(new Error("late validation failure"));
});

test("a synchronous winding failure still observes an earlier pipeline rejection", async () => {
  const d = deviceSpy(), early = deferred(), failure = new Error("second winding");
  let issued = 0;
  d.createRenderPipelineAsync = () => {
    if (++issued === 1) return early.promise;
    throw failure;
  };
  await assert.rejects(createGpuAnimationRenderer(d), e => e === failure);
  assert.equal(issued, 2);
  assert.deepEqual(d.scopes, []);
  assert.ok(d.buffers.every(b => b.destroyed));
  early.reject(new Error("late first winding"));
  await new Promise(resolve => setImmediate(resolve));
});

test("opening the second device scope cannot strand the first or pop the caller's scope", async () => {
  const d = deviceSpy(), failure = new Error("scope unavailable");
  d.pushErrorScope("validation");
  d.pushErrorScope = kind => {
    if (kind === "out-of-memory") throw failure;
    d.scopes.push(kind);
  };
  await assert.rejects(createGpuAnimationRenderer(d), e => e === failure);
  assert.deepEqual(d.scopes, ["validation"]);
  assert.equal(d.buffers.length, 0);
  await d.popErrorScope();
});

test("whenIdle includes earlier error scopes despite later successful queue completion", async () => {
  const d = deviceSpy(),
    r = await createGpuAnimationRenderer(d),
    mesh = await r.addMesh(gpu()),
    early = deferred();
  const pop = d.popErrorScope.bind(d);
  let first = true;
  d.popErrorScope = () => {
    const value = pop();
    if (first) {
      first = false;
      return early.promise;
    }
    return value;
  };
  r.render(frame([mesh]));
  r.render(frame([mesh]));
  let settled = false;
  const pending = r.whenIdle().then(
    () => {
      settled = true;
    },
    (error) => {
      settled = true;
      return error;
    },
  );
  await new Promise((resolve) => setImmediate(resolve));
  const premature = settled;
  early.resolve({ message: "first draw invalid" });
  const error = await pending;
  assert.equal(premature, false);
  assert.equal(error.code, "ANIMATION_RENDER_DEVICE");
  assert.equal(r.failed, true);
  assert.throws(() => r.render(frame([mesh])), code("ANIMATION_RENDER_DEVICE"));
  r.dispose();
});

test("deformation failure is not hidden by successful render queue acknowledgement", async () => {
  const d = deviceSpy(),
    r = await createGpuAnimationRenderer(d),
    error = new Error("bad deformation"),
    g = gpu({ whenIdle: () => Promise.reject(error) }),
    mesh = await r.addMesh(g);
  r.render(frame([mesh]));
  await assert.rejects(r.whenIdle(), (e) => e === error);
  assert.equal(r.failed, true);
  r.dispose();
});

test("synchronous submission failure is terminal and publishes no version", async () => {
  const d = deviceSpy(),
    r = await createGpuAnimationRenderer(d),
    mesh = await r.addMesh(gpu()),
    error = new Error("submit failed");
  d.queue.submit = () => {
    throw error;
  };
  assert.throws(
    () => r.render(frame([mesh])),
    (e) => e === error,
  );
  assert.equal(r.version, 0);
  assert.equal(r.failed, true);
  await assert.rejects(r.whenIdle(), (e) => e === error);
  r.dispose();
});

test("pipeline rejection and device loss release all owned storage", async () => {
  const d = deviceSpy();
  d.createRenderPipelineAsync = () => Promise.reject(new Error("shader failed"));
  await assert.rejects(createGpuAnimationRenderer(d), /shader failed/);
  assert.ok(d.buffers.every((b) => b.destroyed));
  assert.equal(d.scopes.length, 0);
  const next = deviceSpy(),
    r = await createGpuAnimationRenderer(next),
    g = gpu(),
    mesh = await r.addMesh(g, { indices: [0, 1, 2] });
  next.loss.resolve({ message: "device disconnected" });
  await new Promise((resolve) => setImmediate(resolve));
  await assert.rejects(r.whenIdle(), code("ANIMATION_RENDER_LOST"));
  assert.ok(next.buffers.every((b) => b.destroyed));
  assert.equal(g.disposed, false);
  assert.equal(r.failed, true);
  r.dispose();
  assert.equal(mesh.disposed, true);
});

test("failed index registration is cleaned up and the renderer remains usable", async () => {
  const d = deviceSpy(),
    r = await createGpuAnimationRenderer(d),
    pop = d.popErrorScope.bind(d);
  let first = true;
  d.popErrorScope = () => {
    const value = pop();
    if (first) {
      first = false;
      return Promise.resolve({ message: "allocation failed" });
    }
    return value;
  };
  await assert.rejects(r.addMesh(gpu(), { indices: [0, 1, 2] }), code("ANIMATION_RENDER_DEVICE"));
  assert.equal(r.meshCount, 0);
  assert.equal(d.buffers[1].destroyed, true);
  const mesh = await r.addMesh(gpu());
  r.render(frame([mesh]));
  await r.whenIdle();
  r.dispose();
});

test("pending registrations count against capacity and dispose without awaiting validation", async (t) => {
  const d = deviceSpy(),
    r = await createGpuAnimationRenderer(d, { maxMeshes: 1 }),
    slow = deferred(),
    pop = d.popErrorScope.bind(d);
  let first = true;
  d.popErrorScope = () => {
    const value = pop();
    if (first) {
      first = false;
      return slow.promise;
    }
    return value;
  };
  t.after(() => slow.resolve(null));
  const borrowed = gpu();
  let outcome;
  const pending = r.addMesh(borrowed, { indices: [0, 1, 2] }).then(
    mesh => { outcome = mesh; }, error => { outcome = error; });
  await assert.rejects(r.addMesh(gpu()), code("ANIMATION_RENDER_LIMIT"));
  r.dispose();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(outcome?.code, "ANIMATION_RENDER_DISPOSED");
  assert.equal(r.meshCount, 0);
  assert.equal(r.allocatedBytes, 0);
  assert.equal(borrowed.disposed, false);
  slow.resolve(null);
  await pending;
  assert.ok(d.buffers.every((b) => b.destroyed));
});

test("dispose cancels whenIdle without completing submitted work or owning borrowed geometry", async (t) => {
  const d = deviceSpy(), r = await createGpuAnimationRenderer(d), borrowed = gpu(),
    mesh = await r.addMesh(borrowed), fence = deferred();
  t.after(() => fence.resolve());
  let fenceDone = false, outcome;
  fence.promise.then(() => { fenceDone = true; });
  d.queue.onSubmittedWorkDone = () => fence.promise;
  d.destroy = () => assert.fail("The animation renderer does not own the device");
  r.render(frame([mesh]));
  const pending = r.whenIdle().then(value => { outcome = value; }, error => { outcome = error; });
  r.dispose();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(outcome?.code, "ANIMATION_RENDER_DISPOSED");
  assert.equal(fenceDone, false);
  assert.equal(d.submissions.length, 1);
  assert.equal(borrowed.disposed, false);
  assert.equal(r.failed, false);
  assert.equal(r.allocatedBytes, 0);
  fence.resolve();
  await pending;
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(fenceDone, true);
  assert.equal(r.failed, false);
  assert.equal(borrowed.disposed, false);
});

for (const rejected of [false, true])
test(`dispose cancels queued device loss without settling submitted work (rejected=${rejected})`, async (t) => {
  const d = deviceSpy(), r = await createGpuAnimationRenderer(d), borrowed = gpu(),
    mesh = await r.addMesh(borrowed), fence = deferred();
  t.after(() => fence.resolve());
  let fenceOutcome = "pending", outcome;
  fence.promise.then(() => { fenceOutcome = "completed"; }, () => { fenceOutcome = "rejected"; });
  d.queue.onSubmittedWorkDone = () => fence.promise;
  d.destroy = () => assert.fail("The animation renderer does not own the device");
  r.render(frame([mesh]));
  const pending = r.whenIdle().catch(error => { outcome = error; });
  // Settle the native loss promise but retire its owner before the queued
  // notification runs. Neither event can declare the submitted work complete.
  if (rejected) d.loss.reject(new Error("queued native loss rejection"));
  else d.loss.resolve({message: "queued device loss"});
  r.dispose(); r.dispose();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(outcome?.code, "ANIMATION_RENDER_DISPOSED");
  assert.equal(fenceOutcome, "pending");
  assert.equal(r.failed, false);
  assert.equal(r.allocatedBytes, 0);
  assert.ok(d.buffers.every(buffer => buffer.destroyed));
  assert.equal(d.submissions.length, 1);
  assert.equal(borrowed.disposed, false);
  fence.reject(new Error("submitted work failed after disposal"));
  await pending;
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(fenceOutcome, "rejected");
  assert.equal(r.failed, true, "a real GPU completion failure remains observable after disposal");
  assert.equal(borrowed.disposed, false);
});

test("rejected native loss retains its reason and releases all owned storage", async () => {
  const d = deviceSpy(), r = await createGpuAnimationRenderer(d), borrowed = gpu(),
    reason = new Error("native loss rejection");
  await r.addMesh(borrowed, {indices: [0, 1, 2]});
  d.loss.reject(reason);
  await new Promise(resolve => setImmediate(resolve));
  await assert.rejects(r.whenIdle(), error => error === reason);
  assert.equal(r.failed, true);
  assert.equal(r.allocatedBytes, 0);
  assert.ok(d.buffers.every(buffer => buffer.destroyed));
  assert.equal(borrowed.disposed, false);
  r.dispose();
});

test("capabilities and initial uniform budget fail before allocating", async () => {
  for (const [options, change] of [
    [{ maxDraws: 0 }, () => {}],
    [{ maxBytes: 100 }, () => {}],
    [{ format: "depth24plus" }, () => {}],
    [
      {},
      (d) => {
        d.limits.maxUniformBufferBindingSize = 64;
      },
    ],
    [
      {},
      (d) => {
        d.limits.maxDynamicUniformBuffersPerPipelineLayout = 0;
      },
    ],
  ]) {
    const d = deviceSpy();
    change(d);
    await assert.rejects(createGpuAnimationRenderer(d, options));
    assert.equal(d.buffers.length, 0);
  }
});

const uvTriangle = () => [0, 0, 1, 0, 0, 1];
const texture = () => ({ view: {}, sampler: {} });
test("textured draws snapshot UV/RGBA data once and bind each material without dummy textures", async () => {
  const d = deviceSpy(),
    r = await createGpuAnimationRenderer(d),
    g = gpu();
  const tex = texture(),
    uv = uvTriangle(),
    colors = [1, 0, 0, 0.5, 0, 1, 0, 1, 0, 0, 1, 0.25];
  const a = await r.addMesh(g, {
    texCoords: uv,
    vertexColors: colors,
    baseColorTexture: tex,
    alphaMode: "MASK",
  });
  const other = texture(),
    b = await r.addMesh(g, { texCoords: uvTriangle(), baseColorTexture: other });
  uv.fill(9);
  colors.fill(9);
  tex.view = { replacement: true };
  r.render(frame([a, b]));
  await r.whenIdle();
  const [first, second] = d.passes[0].draws;
  assert.equal(first.vertex, g.vertexBuffer);
  assert.equal(first.surface.usage, 32);
  assert.deepEqual(
    [...new Float32Array(first.surface.data)],
    [0, 0, 1, 0, 0, 0.5, 1, 0, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0.25],
  );
  assert.notEqual(first.texture.entries[1].resource, tex.view);
  assert.equal(second.texture.entries[1].resource, other.view);
  assert.equal(first.pipeline, second.pipeline);
  assert.equal(d.pipelines.length, 12, "one cached texture pipeline family");
  assert.deepEqual(
    first.pipeline.vertex.buffers[1].attributes.map((a) => a.shaderLocation),
    [3, 4],
  );
  assert.equal(first.pipeline.layout.bindGroupLayouts[1].entries[1].texture.sampleType, "float");
  const code = first.pipeline.fragment.module.code;
  assert.ok(code.indexOf("textureSample(") < code.indexOf("discard;"));
  assert.match(code, /rgba\.a < draw_info\.options\.x/);
  assert.match(code, /draw_info\.color \* input\.color/);
  const count = d.buffers.length;
  r.render(frame([a, b]));
  assert.equal(d.buffers.length, count);
  r.dispose();
});

test("RGB vertex colors gain opaque alpha and require no sampler or texture capability", async () => {
  const d = deviceSpy();
  d.limits.maxSamplersPerShaderStage = 0;
  d.limits.maxSampledTexturesPerShaderStage = 0;
  const r = await createGpuAnimationRenderer(d),
    colors = [1, 0, 0, 0, 1, 0, 0, 0, 1];
  const mesh = await r.addMesh(gpu(), { vertexColors: colors });
  r.render(frame([mesh]));
  const draw = d.passes[0].draws[0],
    packed = [...new Float32Array(draw.surface.data)];
  assert.deepEqual(packed, [0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 1]);
  assert.doesNotMatch(draw.pipeline.fragment.module.code, /textureSample|@group\(1\)/);
  assert.equal(draw.texture, undefined);
  r.dispose();
});

test("independent affine UV transforms are snapshotted at each submitted use", async () => {
  const d = deviceSpy(),
    r = await createGpuAnimationRenderer(d),
    transform = [2, 3, 4, 5, 6, 7];
  const mesh = await r.addMesh(gpu(), {
    texCoords: uvTriangle(),
    baseColorTexture: texture(),
    uvTransform: transform,
  });
  transform.fill(0);
  r.render(frame([mesh, { mesh, uvTransform: [0, 1, -1, 0, 0.25, 0.5] }]));
  const [a, b] = d.passes[0].draws;
  assert.deepEqual([...a.snapshot.slice(24, 32)], [2, 4, 6, 0, 3, 5, 7, 0]);
  assert.deepEqual([...b.snapshot.slice(24, 32)], [0, -1, 0.25, 0, 1, 0, 0.5, 0]);
  r.render(frame([{ mesh, uvTransform: [1, 0, 0, 1, 9, 9] }]));
  assert.deepEqual([...a.snapshot.slice(24, 32)], [2, 4, 6, 0, 3, 5, 7, 0]);
  r.dispose();
});

test("reused draw slots restore all 13 UV transforms between mapped and bare uses", async () => {
  const d = deviceSpy();
  d.limits.maxInterStageShaderVariables = 16;
  const r = await createGpuAnimationRenderer(d, {textureTransforms: true, threeLights: true});
  const bare = await r.addMesh(gpu());
  const mapped = await r.addMesh(gpu(), {texCoords: uvTriangle(), baseColorTexture: texture()});
  const affine = [2, 3, 4, 5, 6, 7];
  const authored = [2, 4, 6, 0, 3, 5, 7, 0];
  const identity = [1, 0, 0, 0, 0, 1, 0, 0];
  const draw = input => {
    r.render(frame([input]));
    const {group, offset} = d.passes.at(-1).draws[0].uniform;
    return [...new Float32Array(group.entries[0].resource.buffer.data, offset + 256, 13 * 8)];
  };
  try {
    assert.deepEqual(draw({mesh: mapped, uvTransform: affine}), Array(13).fill(authored).flat());
    assert.deepEqual(draw(bare), Array(13).fill(identity).flat());
    const maps = {baseColorTexture: affine};
    assert.deepEqual(draw({mesh: mapped, mapTransforms: maps}), [authored, ...Array(12).fill(identity)].flat());
    assert.deepEqual(draw({mesh: bare, uvTransform: affine}), Array(13).fill(authored).flat());
    const writes = d.writes.length;
    assert.throws(() => draw({mesh: bare, mapTransforms: maps}), {code: "ANIMATION_UV_INPUT"});
    assert.equal(d.writes.length, writes);
    assert.deepEqual(draw(bare), Array(13).fill(identity).flat());
  } finally { r.dispose(); }
});

test("invalid surface descriptors and capabilities fail before device allocation", async () => {
  const d = deviceSpy(),
    r = await createGpuAnimationRenderer(d);
  for (const options of [
    { baseColorTexture: texture() },
    { baseColorTexture: { view: {} }, texCoords: uvTriangle() },
    { baseColorTexture: { ...texture(), flipY: true }, texCoords: uvTriangle() },
    { texCoords: [1, 2] },
    { texCoords: [0, 0, 0, 0, 0, Infinity] },
    { texCoords: [0, 0, 0, 0, 0, 1e300] },
    { vertexColors: [1, 2, 3] },
    { vertexColors: [1, 1, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1] },
    { texCoords: uvTriangle(), uvTransform: [1, 2] },
  ]) {
    await assert.rejects(r.addMesh(gpu(), options));
    assert.equal(d.buffers.length, 1);
    assert.equal(r.meshCount, 0);
  }
  d.limits.maxSamplersPerShaderStage = 0;
  await assert.rejects(
    r.addMesh(gpu(), { texCoords: uvTriangle(), baseColorTexture: texture() }),
    code("ANIMATION_RENDER_LIMIT"),
  );
  assert.equal(d.buffers.length, 1);
  r.dispose();
});

test("invalid last UV transform leaves all prior frame work unsubmitted", async () => {
  const d = deviceSpy(),
    r = await createGpuAnimationRenderer(d),
    mesh = await r.addMesh(gpu(), { vertexColors: Array(9).fill(1) });
  assert.throws(
    () => r.render(frame([mesh, { mesh, uvTransform: [1, 0, 0, 1, NaN, 0] }])),
    code("ANIMATION_RENDER_VALUE"),
  );
  assert.equal(d.writes.length, 0);
  assert.equal(d.passes.length, 0);
  assert.equal(r.version, 0);
  r.render(frame([mesh]));
  await r.whenIdle();
  r.dispose();
});

test("surface plus index allocations are jointly bounded and reclaimed per mesh", async () => {
  const d = deviceSpy(),
    r = await createGpuAnimationRenderer(d, { maxDraws: 1, maxBytes: 336 }),
    t = texture();
  const a = await r.addMesh(gpu(), {
    indices: [0, 1, 2],
    texCoords: uvTriangle(),
    baseColorTexture: t,
  });
  assert.equal(r.allocatedBytes, 336);
  await assert.rejects(
    r.addMesh(gpu(), { vertexColors: Array(9).fill(1) }),
    code("ANIMATION_RENDER_LIMIT"),
  );
  a.dispose();
  assert.equal(r.allocatedBytes, 256);
  assert.ok(d.buffers.slice(1).every((b) => b.destroyed));
  const b = await r.addMesh(gpu(), { vertexColors: Array(9).fill(1) });
  assert.equal(r.allocatedBytes, 328);
  r.dispose();
  assert.equal(b.disposed, true);
  assert.deepEqual(t, { view: {}, sampler: {} });
  assert.equal(r.allocatedBytes, 0);
});

test("pending surface pipelines reserve mesh/buffer capacity and unwind on failure", async () => {
  const d = deviceSpy(),
    r = await createGpuAnimationRenderer(d, { maxDraws: 1, maxBytes: 328 }),
    slow = deferred();
  d.createRenderPipelineAsync = () => slow.promise;
  const pending = r.addMesh(gpu(), { vertexColors: Array(9).fill(1) });
  assert.equal(r.allocatedBytes, 328);
  await assert.rejects(
    r.addMesh(gpu(), { vertexColors: Array(9).fill(1) }),
    code("ANIMATION_RENDER_LIMIT"),
  );
  slow.reject(new Error("surface shader rejected"));
  await assert.rejects(pending, /surface shader rejected/);
  assert.equal(r.allocatedBytes, 256);
  assert.equal(r.meshCount, 0);
  assert.ok(d.buffers.slice(1).every((b) => b.destroyed));
  const plain = await r.addMesh(gpu());
  r.render(frame([plain]));
  await r.whenIdle();
  r.dispose();
});

for (const rejects of [false, true])
test(`dispose cancels pending surface compilation before its late ${rejects ? "rejection" : "success"}`, async (t) => {
  const d = deviceSpy(), r = await createGpuAnimationRenderer(d, {maxDraws: 1}),
    slow = deferred(), borrowed = gpu();
  t.after(() => slow.resolve({}));
  d.createRenderPipelineAsync = () => slow.promise;
  let outcome;
  const pending = r.addMesh(borrowed, {vertexColors: Array(9).fill(1)}).then(
    mesh => { outcome = mesh; }, error => { outcome = error; });
  r.dispose();
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(outcome?.code, "ANIMATION_RENDER_DISPOSED");
  const allocations = d.buffers.length;
  if (rejects) slow.reject(new Error("Late driver shader rejection"));
  else slow.resolve({});
  await pending;
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(r.meshCount, 0);
  assert.equal(r.allocatedBytes, 0);
  assert.equal(d.buffers.length, allocations);
  assert.ok(d.buffers.every(buffer => buffer.destroyed));
  assert.equal(borrowed.disposed, false);
  assert.equal(r.failed, false);
});

test("surface bind-group validation errors clean up attributes without owning the borrowed texture", async () => {
  const d = deviceSpy(),
    r = await createGpuAnimationRenderer(d),
    bind = d.createBindGroup,
    t = texture();
  d.createBindGroup = (descriptor) => {
    if (descriptor.entries.length === 2) throw new Error("invalid texture view");
    return bind(descriptor);
  };
  await assert.rejects(
    r.addMesh(gpu(), { texCoords: uvTriangle(), baseColorTexture: t }),
    /invalid texture view/,
  );
  assert.equal(r.meshCount, 0);
  assert.equal(r.allocatedBytes, 262144);
  assert.ok(d.buffers.slice(1).every((b) => b.destroyed));
  assert.deepEqual(t, { view: {}, sampler: {} });
  r.dispose();
});

function normalGpu() {
  return gpu({
    vertexLayout: {
      arrayStride: 40,
      stepMode: "vertex",
      attributes: [
        { shaderLocation: 0, offset: 0, format: "float32x3" },
        { shaderLocation: 1, offset: 12, format: "float32x3" },
      ],
    },
  });
}
const lighting = (lights = []) => ({ cameraPosition: [0, 0, 5], lights });
test("Studio deformed meshes compile both opaque windings and keep later blend and side choices distinct", async t => {
  const d = deviceSpy();
  const r = await createGpuAnimationRenderer(d, {deferDrawArena: true, visualQuality: {forwardStudio: true}});
  t.after(() => r.dispose());
  const g = normalGpu(), material = {shading: "lambert"};
  const [a, b] = await Promise.all([r.addMesh(g, material), r.addMesh(g, material)]);
  assert.equal(d.pipelines.length, 2);
  const reflected = identity();
  reflected[0] = -1;
  const two = await r.addMesh(g, {...material, doubleSided: true});
  const glass = await r.addMesh(g, {...material, alphaMode: "BLEND"});
  const count = d.pipelines.length;
  const again = await r.addMesh(g, material);
  r.render(frame([a, {mesh: b, worldMatrix: reflected}, {mesh: two, worldMatrix: reflected}, glass, again],
    {lighting: lighting()}));
  const draws = d.passes.at(-1).draws.map(draw => draw.pipeline);
  assert.deepEqual(draws.map(p => [p.primitive.frontFace, p.primitive.cullMode, !!p.fragment.targets[0].blend]), [
    ["ccw", "back", false], ["cw", "back", false], ["cw", "none", false],
    ["ccw", "back", true], ["ccw", "back", false],
  ]);
  assert.equal(draws[0], draws[4]);
  assert.equal(d.pipelines.length, count);
});

test("lit registration reuses deformed normals and creates light storage only on demand", async () => {
  const d = deviceSpy(),
    r = await createGpuAnimationRenderer(d, { maxDraws: 2 });
  assert.equal(r.allocatedBytes, 512);
  const g = normalGpu(),
    a = await r.addMesh(g, { shading: "lambert" }),
    b = await r.addMesh(g, {
      shading: "metallic-roughness",
      metallicFactor: 0.25,
      roughnessFactor: 0.5,
    });
  assert.equal(r.allocatedBytes, 512 + 544);
  assert.equal(d.buffers.length, 2);
  assert.equal(d.pipelines.length, 14);
  r.render(
    frame([a, b], {
      lighting: lighting([
        { type: "directional", direction: [0, 0, -10], color: [0.5, 1, 0.25], intensity: 4 },
      ]),
    }),
  );
  const [first, second] = d.passes[0].draws;
  assert.equal(first.pipeline, second.pipeline);
  assert.equal(first.vertex, g.vertexBuffer);
  assert.equal(first.pipeline.vertex.buffers.length, 1);
  assert.deepEqual(
    first.pipeline.vertex.buffers[0].attributes.map((a) => [a.offset, a.shaderLocation]),
    [
      [0, 0],
      [12, 1],
    ],
  );
  assert.equal(first.snapshot[22], 1);
  assert.equal(second.snapshot[22], 2);
  assert.equal(second.snapshot[23], 0.25);
  assert.equal(second.snapshot[63], 0.5);
  assert.deepEqual([...first.lights.slice(0, 5)], [0, 0, 5, 0, 1]);
  assert.equal(first.lights[10], -1);
  assert.deepEqual([...first.lights.slice(12, 16)], [2, 4, 1, 0]);
  assert.equal(d.writes.length, 2, "one light upload for the whole frame");
  r.dispose();
  assert.equal(g.disposed, false);
  assert.ok(d.buffers.every((b) => b.destroyed));
});

test("inverse-transpose normal snapshots handle nonuniform scale, shear and reflected double sides", async () => {
  const d = deviceSpy(),
    r = await createGpuAnimationRenderer(d),
    mesh = await r.addMesh(normalGpu(), { shading: "lambert", doubleSided: true });
  const world = identity();
  world[0] = 2;
  world[4] = 1;
  world[5] = 3;
  world[10] = 4;
  world[12] = 10;
  const reflection = world.slice();
  reflection[0] = -2;
  r.render(
    frame(
      [
        { mesh, worldMatrix: world },
        { mesh, worldMatrix: reflection },
      ],
      { lighting: lighting() },
    ),
  );
  const [a, b] = d.passes[0].draws;
  assert.deepEqual([...a.snapshot.slice(32, 48)], world);
  const expected = [0.5, -1 / 6, 0, 0, 0, 1 / 3, 0, 0, 0, 0, 0.25, 0];
  a.snapshot.slice(48, 60).forEach((v, i) => assert.ok(Math.abs(v - expected[i]) < 1e-6));
  assert.equal(b.snapshot[48], -0.5);
  assert.ok(Math.abs(b.snapshot[49] - 1 / 6) < 1e-6);
  assert.equal(a.pipeline.primitive.cullMode, "none");
  assert.equal(a.pipeline.primitive.frontFace, "ccw");
  assert.equal(b.pipeline.primitive.cullMode, "none");
  assert.equal(b.pipeline.primitive.frontFace, "cw");
  r.dispose();
});

test("PBR factors and emission may vary per draw without recompilation or buffer replacement", async () => {
  const d = deviceSpy(),
    r = await createGpuAnimationRenderer(d),
    emission = [0.2, 0.1, 0];
  const mesh = await r.addMesh(normalGpu(), {
    shading: "metallic-roughness",
    emissiveFactor: emission,
  });
  emission.fill(100);
  const count = d.pipelines.length,
    allocations = d.buffers.length;
  r.render(
    frame([mesh, { mesh, metallicFactor: 0, roughnessFactor: 0.2, emissiveFactor: [0, 0, 1] }], {
      lighting: lighting(),
    }),
  );
  const [a, b] = d.passes[0].draws;
  assert.equal(a.snapshot[23], 1);
  assert.equal(a.snapshot[63], 1);
  assert.ok(Math.abs(a.snapshot[60] - 0.2) < 1e-6);
  assert.equal(b.snapshot[23], 0);
  assert.ok(Math.abs(b.snapshot[63] - 0.2) < 1e-6);
  assert.equal(b.snapshot[62], 1);
  assert.equal(count, d.pipelines.length);
  assert.equal(allocations, d.buffers.length);
  r.render(frame([{ mesh, roughnessFactor: 0 }], { lighting: lighting() }));
  assert.equal(a.snapshot[63], 1);
  r.dispose();
});

test("point/spot lights pack range and cones and later frames retain prior lighting versions", async () => {
  const d = deviceSpy(),
    r = await createGpuAnimationRenderer(d),
    mesh = await r.addMesh(normalGpu(), { shading: "lambert" });
  const lights = [
    { type: "point", position: [1, 2, 3], intensity: 9, range: 10 },
    {
      type: "spot",
      position: [0, 0, 4],
      direction: [0, 0, -2],
      intensity: 2,
      innerConeAngle: 0.2,
      outerConeAngle: 0.7,
    },
  ];
  r.render(frame([mesh], { lighting: lighting(lights) }));
  const before = d.passes[0].draws[0].lights;
  assert.equal(before[4], 2);
  assert.deepEqual([...before.slice(8, 11)], [1, 2, 3]);
  assert.equal(before[15], 1);
  assert.equal(before[19], 10);
  assert.equal(before[31], 2);
  assert.equal(before[34], -1);
  assert.ok(Math.abs(before[36] - Math.cos(0.2)) < 1e-6);
  assert.ok(Math.abs(before[37] - Math.cos(0.7)) < 1e-6);
  lights[0].intensity = 1;
  r.render(frame([mesh], { lighting: lighting(lights) }));
  assert.equal(before[12], 9);
  assert.equal(d.passes[1].draws[0].lights[12], 1);
  r.render(frame([mesh], { lighting: lighting() }));
  assert.equal(d.passes[2].draws[0].lights[4], 0);
  r.dispose();
});

test("Studio retains narrow spot penumbrae when both source cosines round to the same float", async () => {
  const outer = Math.PI / 9000, inner = outer * .75;
  assert.equal(Math.fround(Math.cos(inner)), Math.fround(Math.cos(outer)));
  for (const enhanced of [false, true]) {
    const d = deviceSpy(), r = await createGpuAnimationRenderer(d, {threeLights: true,
      ...(enhanced ? {visualQuality: {bulbHighlights: true}} : {})});
    try {
      const mesh = await r.addMesh(normalGpu(), {shading: "lambert"});
      const spot = {type: "spot", position: [0,0,1], innerConeAngle: inner, outerConeAngle: outer};
      r.render(frame([mesh], {lighting: {...lighting([spot, {...spot, innerConeAngle:outer}]), viewMatrix:identity()}}));
      const packet = d.passes[0].draws[0].lights;
      assert.equal(packet[36], packet[37]);
      if (!enhanced) assert.equal(packet[20], Math.fround(Math.cos(inner)));
      else {
        const theta = (outer + inner) / 2;
        const ray = Math.fround(Math.sin(theta)), dz = 1 - Math.fround(Math.cos(theta));
        const t = (-ray*ray - dz*dz - packet[21]) / (packet[20] - packet[21]);
        const expected = (Math.cos(theta) - Math.cos(outer)) / (Math.cos(inner) - Math.cos(outer));
        assert.ok(Math.abs(t - expected) < 1e-5);
      }
    } finally { r.dispose(); }
  }
});

test("orthographic lighting explicitly uses parallel view rays", async () => {
  const d = deviceSpy(),
    r = await createGpuAnimationRenderer(d),
    mesh = await r.addMesh(normalGpu(), { shading: "metallic-roughness" });
  r.render(frame([mesh], { lighting: { viewDirection: [0, 0, 10], lights: [] } }));
  assert.deepEqual([...d.passes[0].draws[0].lights.slice(0, 4)], [0, 0, 1, 1]);
  assert.throws(
    () =>
      r.render(
        frame([mesh], { lighting: { cameraPosition: [0, 0, 5], viewDirection: [0, 0, 1] } }),
      ),
    code("ANIMATION_RENDER_LIGHT"),
  );
  assert.throws(
    () => r.render(frame([mesh], { lighting: { viewDirection: [0, 0, 0] } })),
    code("ANIMATION_RENDER_LIGHT"),
  );
  r.dispose();
});

test("an environment-capable Studio pipeline keeps full fallback lighting until a map is bound", async () => {
  const d = deviceSpy();
  const r = await createGpuAnimationRenderer(d, { threeLights: true, environment: true, visualQuality: { forwardStudio: true } });
  try {
    const mesh = await r.addMesh(normalGpu(), { shading: "metallic-roughness" });
    r.render(frame([mesh], { lighting: { ...lighting(), viewMatrix: identity() }, environment: null }));
    assert.equal(d.passes[0].draws[0].lights[6], Math.fround(0.6));
  } finally { r.dispose(); }
});

test("forward fill respects colored hemisphere light without dimming a neutral rig", async () => {
  const d = deviceSpy();
  const r = await createGpuAnimationRenderer(d, {threeLights: true, indirectLights: true, visualQuality: {forwardStudio: true}});
  try {
    const mesh = await r.addMesh(normalGpu(), {shading: "metallic-roughness"});
    const fill = (color, groundColor, intensity = 1) => {
      const lights = [{type:"directional", intensity:2.5}, {type:"hemisphere", color, groundColor, intensity}];
      r.render(frame([mesh], {lighting: {...lighting(lights), viewMatrix:identity()}}));
      return d.passes.at(-1).draws[0].lights[6];
    };
    const white = [1,1,1], blue = [0.25,0.5,0.75];
    assert.equal(fill(white,white), 1);
    assert.ok(fill(blue,white) < 0.15);
    assert.ok(fill(white,blue) < 0.15);
    assert.equal(fill(blue,blue,0), 1);
  } finally { r.dispose(); }
});

test("forward fixtures leave source indices intact and clear their slots on the next view", async () => {
  const d = deviceSpy();
  const r = await createGpuAnimationRenderer(d, { threeLights: true, visualQuality: { forwardStudio: true } });
  try {
    const mesh = await r.addMesh(normalGpu(), { shading: "metallic-roughness" });
    const source = lighting([{ type: "point", position: [3, 4, 5] }]);
    const strip = [1, 2, 3, 0.125, 5, 1, 0, 8, 0, 1, 0, 2, 1, 0, 0, 0];
    const draw = override => r.render(frame([mesh], {lighting: {...source, ...override}}));
    draw({fixtures: [strip]});
    draw({contactSlots: 0x3ffff});
    const [a, b] = d.passes.map(p => p.draws[0].lights);
    assert.deepEqual([...a.slice(4, 6)], [1, 1]);
    assert.deepEqual([...a.slice(8, 11)], [3, 4, 5]);
    assert.deepEqual([...a.slice(24, 40)], strip);
    assert.equal(b[5], 0);
    assert.ok(b.slice(24, 40).every(x => x === 0));
    assert.throws(() => draw({fixtures: Array(5).fill(strip)}), /Fixture count/);
  } finally { r.dispose(); }
});

test("a glazed room can mix unlit and shaded draws without a dangling sun shader reference", async () => {
  const d = deviceSpy();
  const surfaceLight = createSurfaceLight(d, { glazing: true });
  const r = await createGpuAnimationRenderer(d, { threeLights: true, visualQuality: { forwardStudio: true, surfaceLight } });
  try {
    const unlit = await r.addMesh(gpu());
    const lit = await r.addMesh(normalGpu(), { shading: "metallic-roughness" });
    r.render(frame([unlit, lit], { lighting: lighting() }));
    const [plain, shaded] = d.passes[0].draws.map(draw => draw.pipeline.fragment.module.code);
    assert.doesNotMatch(plain, /sun_filter|sun_air/);
    assert.match(shaded, /let air = sun_filter\(input.world, lighting.camera, input.position.xy\)/);
    assert.match(shaded, /sun_air\(rgb,air\)/);
  } finally { r.dispose(); }
});

if (process.env.F3D_SURFACE_GPU === "1") test("Studio compiles textured draw shaders with the dry and water room bindings and anchors solid grain", async () => {
  const { launchChromeWebGpuSession } = await import("../../tests/e2e/webgpu_renderer/chrome_gpu_verify.mjs");
  const chrome = await launchChromeWebGpuSession({requireHardware:true});
  try {
    const modules = [];
    let solid;
    for (const water of [false, true]) {
      const d = deviceSpy();
      d.createTexture = desc => ({...desc, createView:view=>({view}), destroy(){}});
      d.createSampler = desc => desc;
      const surfaceLight = createSurfaceLight(d, { water, glossy:true, glazing:true, propShadows:true,
        mixedDaylight:!water, filteredContacts:true, filteredProbes:true });
      const r = await createGpuAnimationRenderer(d, {threeLights:true, visualQuality:{forwardStudio:true, surfaceLight}});
      try {
        const mesh = await r.addMesh(normalGpu(), {
          shading:"metallic-roughness", baseColorTexture:texture(), texCoords:uvTriangle(),
        });
        r.render(frame([mesh], {lighting:lighting()}));
        const {code} = d.passes.flatMap(p=>p.draws).at(-1).pipeline.fragment.module;
        assert.match(code, /fn surface_finish/);
        assert.match(code, /fn filtered_axis/);
        modules.push({name:water?"pool":"dry",code});
        if (!water) {
          const metal = await r.addMesh(normalGpu(), {shading:"metallic-roughness"});
          r.render(frame([metal], {lighting:lighting()}));
          solid = d.passes.flatMap(p=>p.draws).at(-1).pipeline.fragment.module.code;
          assert.match(solid, /fn solid_finish/);
          modules.push({name:"metal",code:solid});
        }
      } finally { r.dispose(); }
    }
    const result = await chrome.verifyWgslModules(modules);
    assert.ok(result.ok, result.error);
    for (const mod of result.result) assert.ok(mod.ok, JSON.stringify(mod));
    const probe = (code, body) => chrome.runGpuScript(`async ({device}, code) => {
      const module=device.createShaderModule({code});
      const pipeline=await device.createRenderPipelineAsync({layout:'auto',
        vertex:{module,entryPoint:'strip'},fragment:{module,entryPoint:'tile',targets:[{format:'rgba16float'}]}});
      const texture=device.createTexture({size:[32,2],format:'rgba16float',usage:17});
      const read=device.createBuffer({size:512,usage:9});
      const enc=device.createCommandEncoder();
      const pass=enc.beginRenderPass({colorAttachments:[{view:texture.createView(),loadOp:'clear',storeOp:'store'}]});
      pass.setPipeline(pipeline);pass.draw(3);pass.end();
      enc.copyTextureToBuffer({texture},{buffer:read,bytesPerRow:256},[32,2]);
      device.queue.submit([enc.finish()]);await read.mapAsync(1);
      const row=Array.from(new Float16Array(read.getMappedRange()));
      read.unmap();read.destroy();texture.destroy();return row;
    }`, code+`
      @vertex fn strip(@builtin(vertex_index) i:u32)->@builtin(position) vec4f {
        return vec4f(f32(i&1u)*4.0-1.0,f32(i>>1u)*4.0-1.0,0,1);
      }
      @fragment fn tile(@builtin(position) p:vec4f)->@location(0) vec4f {
        ${body}
      }`);
    // A grazing pan sees two tile rows per pixel but resolves the other
    // axis. Reversing and rotating its UVs must preserve the joint.
    const sample = await probe(modules[0].code, `
        let uv=vec2f((p.x-0.5)/32.0,p.y*2.0);
        let n=vec3f(0,1,0);
        let w=vec3f(p.x,0,p.y);
        let a=surface_finish(n,w,uv,vec3f(1),0.4,2);
        let b=surface_finish(n,w,-uv.yx,vec3f(1),0.4,33);
        let axis=vec2f(0.25/512.0,0);
        let offset=vec2f((p.x-0.5)/(32.0*512.0),0);
        let fit=compact_mirror(vec2f(0.5)+offset,select(axis,axis+axis.yx,p.y>1.0),axis.yx);
        return vec4f(a.w,b.w,glaze_albedo,f32(fit));
    `);
    assert.ok(sample.ok, sample.error);
    const row=sample.result;
    assert.ok(row[0]>.7 && Math.abs(row[64]-.41)<.002);
    for (let i=0;i<64;i++) {
      assert.equal(row[4*i],row[4*i+1]);
      assert.equal(row[4*i+2],1,"authored joints keep their original albedo");
      assert.equal(row[4*i+3],Number(i<8 || (i>24 && i<32)),"rotated and boundary taps keep four samples");
    }
    // The same point moves from one pixel quad to the next. Both slope
    // components must travel with the metal, including across cell edges.
    const pan = await probe(solid, `
      let w=vec3f(p.xy,0)/512.0;
      let local=w+vec3f(-0.03125,0.125,0.25);
      let n=vec3f(0,0,1);
      let a=solid_finish(n,local,w,0.24,1.0,true);
      let b=solid_finish(n,local-vec3f(1.0/512.0,0,0),w,0.24,1.0,true);
      return vec4f(a.xy,b.xy);
    `);
    assert.ok(pan.ok, pan.error);
    const g=pan.result;
    assert.ok(Math.max(...g)-Math.min(...g) > 0.01, "the finish must still have relief");
    for (let i=0;i<64;i++) if (i%32!==31)
      assert.deepEqual(g.slice(4*i,4*i+2),g.slice(4*i+6,4*i+8),`grain moved at sample ${i}`);
    // The integrated derivative must equal the endpoint height difference
    // divided by width, even across a negative lattice coordinate.
    const slopes = await probe(solid, `
      let q=vec3f(p.x-16.0,8.0-p.x,p.x-11.0)/8.0;
      let h=vec3f(0.5,0.25,1.0)/p.y*0.5;
      let a=solid_grain(q,h);
      let z=vec3f(0);
      let x=vec3f(h.x,0,0)*0.5;
      let y=vec3f(0,h.y,0)*0.5;
      let t=vec3f(0,0,h.z)*0.5;
      let delta=vec3f(solid_grain(q+x,z).w-solid_grain(q-x,z).w,
                      solid_grain(q+y,z).w-solid_grain(q-y,z).w,
                      solid_grain(q+t,z).w-solid_grain(q-t,z).w);
      return vec4f(a.xyz-delta/h,a.w-solid_grain(q,z).w);
    `);
    assert.ok(slopes.ok, slopes.error);
    assert.ok(slopes.result.every(e=>Math.abs(e)<1e-5), "integrated slopes and scalar height agree");
  } finally { await chrome.close(); }
});

test("studio relief follows each accepted draw and leaves authored normal maps alone", async () => {
  for (const forwardStudio of [true, false]) {
    const d = deviceSpy();
    const renderer = await createGpuAnimationRenderer(d, { threeLights: true, visualQuality: { forwardStudio } });
    try {
      const options = { shading: "metallic-roughness", baseColorTexture: texture(), texCoords: uvTriangle() };
      const mesh = await renderer.addMesh(normalGpu(), options);
      const mapped = await renderer.addMesh(normalGpu(), { ...options, normalTexture: texture() });
      const solid = await renderer.addMesh(normalGpu(), { shading: "metallic-roughness" });
      const source = { desc: [{ finish: 2 }] };
      renderer.render(frame([{ mesh, source }, mesh, mapped, solid], { lighting: lighting() }));
      const [tile, plain, authored, untextured] = d.passes[0].draws;
      assert.equal(tile.snapshot[39], forwardStudio ? 2 : 0);
      assert.equal(plain.snapshot[39], 0);
      const code = tile.pipeline.fragment.module.code;
      if (forwardStudio) {
        assert.match(code, /normal = finish.xyz/);
        assert.match(code, /source_roughness = finish.w/);
      } else assert.doesNotMatch(code, /surface_finish/);
      assert.doesNotMatch(authored.pipeline.fragment.module.code, /surface_finish|solid_finish/);
      const bare = untextured.pipeline.fragment.module.code;
      if (forwardStudio) {
        assert.match(bare, /out.finish_pos = position/);
        assert.match(bare, /let finish = solid_finish\(.*input.finish_pos/);
        assert.match(bare, /rgba.rgb \* finish_albedo/);
      } else assert.doesNotMatch(bare, /solid_finish|finish_pos/);
    } finally { renderer.dispose(); }
  }
});

test("daylight leaves unrelated and UV-mapped shaders alone with alpha hashing enabled", async () => {
  const d = deviceSpy();
  const renderer = await createGpuAnimationRenderer(d, { threeLights: true,
    visualQuality: { forwardStudio: true, daylightSky: true, hashedAlpha: true } });
  try {
    const material = { shading: "metallic-roughness" };
    const bare = await renderer.addMesh(normalGpu(), material);
    const mapped = await renderer.addMesh(normalGpu(), { ...material, baseColorTexture: texture(), texCoords: uvTriangle() });
    const daylight = new Float32Array([1,0,0,.1, 0,1,0,.3, 0,.6,-.8,.75, .2,.4,.6,1]);
    const source = { daylight };
    renderer.render(frame([{ mesh: bare, source }, bare, { mesh: mapped, source }, mapped], { lighting: lighting() }));
    const [unmapped, plain, textured, reference] = d.passes[0].draws;
    assert.deepEqual(unmapped.snapshot, plain.snapshot);
    assert.deepEqual(textured.snapshot, reference.snapshot);
    const code = unmapped.pipeline.fragment.module.code;
    assert.match(code, /hash_pos:/);
    for (const draw of [unmapped, plain, textured, reference]) {
      assert.doesNotMatch(draw.pipeline.fragment.module.code, /exterior_finish|fn window_light|daylight_sky|cloud_noise/);
    }
  } finally { renderer.dispose(); }
});

test("fixed composed lighting shares one lens shader across light order and frame changes", async () => {
  for (const lensLighting of [true,false]) {
    const d=deviceSpy();
    const r=await createGpuAnimationRenderer(d,{threeLights:true,indirectLights:true,visualQuality:{lensLighting}});
    try {
      const mesh=await r.addMesh(normalGpu(),{shading:"metallic-roughness",roughnessFactor:0.6});
      const fill={type:"ambient"}, lamp={type:"point",position:[0,0,3]};
      for (const lights of [[fill,lamp],[lamp,fill],[fill],[]])
        r.render(frame([mesh],{lighting:{cameraPosition:[0,0,3],lights}}));
      const draws=d.passes.flatMap(pass=>pass.draws);
      assert.equal(draws.length,4);
      assert.equal(new Set(draws.map(draw=>draw.pipeline)).size,1);
      const shader=draws[0].pipeline.fragment.module.code;
      assert.equal(shader.includes("lens_key"),lensLighting);
      assert.equal(shader.includes("lens_fill"),lensLighting);
      if(lensLighting){
        assert.match(shader,/smoothstep\(0\.0,0\.01,incident\)/);
        assert.match(shader,/d \/ head\.direction\.w/);
        assert.match(shader,/lighting.camera.w == 0.0 && draw_info.options.y == 0.0/);
        assert.match(shader,/var result = emission;/);
      }
    } finally { r.dispose(); }
  }
});

test("packed normals share the map layout, but never use the RGB length as mip variance", async () => {
  const d=deviceSpy(),r=await createGpuAnimationRenderer(d,{threeLights:true,
    visualQuality:{forwardStudio:true,specularAA:'kaplanyan-hill'}});
  try {
    const opts={shading:'metallic-roughness',normalTexture:texture(),texCoords:uvTriangle()};
    await assert.rejects(r.addMesh(normalGpu(),{shading:'phong',packedNormalMap:true}),{code:'ANIMATION_RENDER_OPTIONS'});
    await assert.rejects(r.addMesh(normalGpu(),{...opts,packedNormalMap:1}),{code:'ANIMATION_RENDER_OPTIONS'});
    await assert.rejects(r.addMesh(normalGpu(),{...opts,shading:'phong',normalScale:[1,1e40]}),{code:'ANIMATION_RENDER_VALUE'});
    const rgb=await r.addMesh(normalGpu(),opts);
    const rg=await r.addMesh(normalGpu(),{...opts,packedNormalMap:true});
    r.render(frame([rgb,rg],{lighting:lighting()}));
    const [full,packed]=d.passes[0].draws.map(draw=>draw.pipeline.fragment.module.code);
    assert.match(full,/let slope_variance/);
    assert.doesNotMatch(full,/mapped\.z = sqrt/);
    assert.match(packed,/mapped\.z = sqrt\(saturate/);
    assert.doesNotMatch(packed,/slope_variance|bump_pixels/);
  } finally { r.dispose(); }
});

test("forward studio filters normal-map variance before normalization only for mapped standard materials", async () => {
  for (const forwardStudio of [true,false]) {
    const d=deviceSpy();
    const r=await createGpuAnimationRenderer(d,{threeLights:true,visualQuality:{forwardStudio,specularAA:'kaplanyan-hill',horizonSpecularOcclusion:true}});
    try {
      const mesh=await r.addMesh(normalGpu(),{shading:'metallic-roughness',roughnessFactor:0.1,
        normalTexture:texture(),texCoords:uvTriangle(),normalScale:[0.8,0.5]});
      r.render(frame([mesh],{lighting:lighting()}));
      const shader=d.passes[0].draws[0].pipeline.fragment.module.code;
      if(forwardStudio){
        assert.match(shader,/let bump_pixels = fwidth\(input\..*textureDimensions\(normal_map_texture\)/);
        assert.match(shader,/let slope_variance = subpixel .*dot\(mapped,mapped\)/);
        assert.ok(shader.indexOf('let slope_variance') < shader.indexOf('normal = unit_vector(tangent'));
        assert.match(shader,/f3d_kaplanyan_hill_roughness\(max\(mip_roughness/);
        assert.match(shader,/fresnel \* spec \* indirect_horizon/);
        assert.match(shader,/indirect_visibility\(horizon_geo_n, normal, view, roughness\)/);
      } else assert.doesNotMatch(shader,/slope_variance|indirect_horizon/);
    } finally { r.dispose(); }
  }
});

test("default softboxes fade both reflected lobes at the horizon only on the studio path", async () => {
  for (const forwardStudio of [true, false]) {
    const d = deviceSpy();
    const r = await createGpuAnimationRenderer(d, {threeLights: true, visualQuality: {forwardStudio}});
    try {
      const mesh = await r.addMesh(normalGpu(), {shading: "metallic-roughness", roughnessFactor: 0.8});
      r.render(frame([mesh], {lighting: lighting()}));
      const shader = d.passes[0].draws[0].pipeline.fragment.module.code;
      if (forwardStudio) {
        assert.match(shader, /energy \* smoothstep\(vec2f\(0\.0\), vec2f\(0\.55\), facing\)/);
        assert.match(shader, /let cards = .*projected\.x .*projected\.y/);
        assert.match(shader, /if \(lighting.light_params.x == 0\.0\) \{\s+basis = mat3x3f/);
        assert.match(shader, /let window_light = profile \* profile \* band_width \/ radius/);
      } else assert.doesNotMatch(shader, /let cards =|window_light|room_light/);
    } finally { r.dispose(); }
  }
});

test("lit textured/colored draws bind both material and lights and retain alpha blending", async () => {
  const d = deviceSpy(),
    r = await createGpuAnimationRenderer(d),
    t = texture();
  const mesh = await r.addMesh(normalGpu(), {
    shading: "metallic-roughness",
    alphaMode: "BLEND",
    baseColorTexture: t,
    texCoords: uvTriangle(),
    vertexColors: Array(9).fill(0.5),
  });
  r.render(frame([mesh], { lighting: lighting() }));
  const draw = d.passes[0].draws[0];
  assert.equal(draw.groups.get(1).entries[1].resource, t.view);
  assert.equal(draw.groups.get(2).entries[0].resource.size, 544);
  assert.equal(draw.pipeline.depthStencil.depthWriteEnabled, false);
  assert.equal(draw.pipeline.vertex.buffers.length, 2);
  const shader = draw.pipeline.fragment.module.code;
  assert.match(shader, /normal_from_local \* normal/);
  assert.match(shader, /@builtin\(front_facing\)/);
  assert.match(shader, /fresnel \* distribution \* visibility/);
  assert.ok(shader.indexOf("textureSample(") < shader.indexOf("discard;"));
  r.dispose();
});

test("missing normals, unsupported shading and invalid factors fail before light allocation", async () => {
  const d = deviceSpy(),
    r = await createGpuAnimationRenderer(d);
  await assert.rejects(r.addMesh(gpu(), { shading: "lambert" }), code("ANIMATION_RENDER_NORMAL"));
  for (const options of [
    { shading: "unknown-shading-model" },
    { shading: "lambert", roughnessFactor: 0.5 },
    { shading: "metallic-roughness", metallicFactor: -1 },
    { shading: "metallic-roughness", roughnessFactor: 2 },
    { shading: "lambert", emissiveFactor: [-1, 0, 0] },
    { shading: "lambert", baseColor: [2, 1, 1, 1] },
    { shading: "lambert", vertexColors: Array(9).fill(2) },
  ]) {
    await assert.rejects(r.addMesh(normalGpu(), options));
    assert.equal(d.buffers.length, 1);
    assert.equal(r.meshCount, 0);
  }
  r.dispose();
});

test("invalid lighting, normals or final material overrides reject the whole frame before writes", async () => {
  const d = deviceSpy(),
    r = await createGpuAnimationRenderer(d),
    mesh = await r.addMesh(normalGpu(), { shading: "metallic-roughness" }),
    singular = identity();
  singular[0] = 0;
  const malformed = [
    { type: "area" },
    { type: "directional", direction: [0, 0, 0] },
    { type: "point", position: [0, 0, 1], range: 0 },
    { type: "spot", position: [0, 0, 1], innerConeAngle: 1, outerConeAngle: 0.5 },
    { type: "directional", intensity: -1 },
  ];
  const frames = [
    frame([mesh]),
    frame([{ mesh, worldMatrix: singular }], { lighting: lighting() }),
    frame([mesh, { mesh, roughnessFactor: NaN }], { lighting: lighting() }),
    frame([mesh], {
      lighting: lighting(Array.from({ length: 9 }, () => ({ type: "directional" }))),
    }),
    ...malformed.map((light) => frame([mesh], { lighting: lighting([light]) })),
  ];
  for (const input of frames) {
    assert.throws(() => r.render(input));
    assert.equal(d.writes.length, 0);
    assert.equal(d.passes.length, 0);
    assert.equal(r.version, 0);
  }
  r.render(frame([mesh], { lighting: lighting() }));
  await r.whenIdle();
  r.dispose();
});

test("lighting buffers count toward budgets and insufficient lighting capabilities allocate nothing", async () => {
  const d = deviceSpy(),
    r = await createGpuAnimationRenderer(d, { maxDraws: 1, maxBytes: 799 });
  await assert.rejects(
    r.addMesh(normalGpu(), { shading: "lambert" }),
    code("ANIMATION_RENDER_LIMIT"),
  );
  assert.equal(r.allocatedBytes, 256);
  r.dispose();
  const next = deviceSpy(),
    ready = await createGpuAnimationRenderer(next, { maxDraws: 1, maxBytes: 800 });
  const mesh = await ready.addMesh(normalGpu(), { shading: "lambert" });
  assert.equal(ready.allocatedBytes, 800);
  mesh.dispose();
  ready.dispose();
  assert.equal(ready.allocatedBytes, 0);
  const limited = deviceSpy(),
    other = await createGpuAnimationRenderer(limited);
  limited.limits.maxUniformBuffersPerShaderStage = 1;
  await assert.rejects(
    other.addMesh(normalGpu(), { shading: "lambert" }),
    code("ANIMATION_RENDER_LIMIT"),
  );
  assert.equal(limited.buffers.length, 1);
  other.dispose();
});

test("attachment store operations select independent aspects and retain MSAA resolves", async () => {
  const d = deviceSpy(); Object.assign(d.limits, {maxColorAttachments: 8, maxColorAttachmentBytesPerSample: 32});
  const r = await createGpuAnimationRenderer(d, {
    colorFormats: ["rgba8unorm", "rgba16float"], depthFormat: "depth24plus-stencil8", sampleCount: 4,
  });
  const colorViews = [{color: 0}, {color: 1}], resolveTargets = [{resolve: 0}, {resolve: 1}];
  const policies = [{}, {storeOp: "discard"}, {depthStoreOp: "discard"}, {stencilStoreOp: "discard"},
    {storeOp: "discard", depthStoreOp: "discard", stencilStoreOp: "discard"}, {}];
  for (const policy of policies) {
    r.render(frame([], {colorView: colorViews[0], colorViews, resolveTarget: resolveTargets[0], resolveTargets,
      loadOp: "load", depthLoadOp: "load", stencilLoadOp: "load", ...policy}));
    const descriptor = d.passes.at(-1).descriptor;
    assert.deepEqual(descriptor.colorAttachments.map(attachment => attachment.storeOp),
      Array(2).fill(policy.storeOp ?? "store"));
    assert.deepEqual(descriptor.colorAttachments.map(attachment => attachment.resolveTarget), resolveTargets);
    assert.ok(descriptor.colorAttachments.every(attachment => attachment.loadOp === "load"));
    assert.equal(descriptor.depthStencilAttachment.depthStoreOp, policy.depthStoreOp ?? "store");
    assert.equal(descriptor.depthStencilAttachment.stencilStoreOp, policy.stencilStoreOp ?? "store");
    assert.equal(descriptor.depthStencilAttachment.depthLoadOp, "load");
    assert.equal(descriptor.depthStencilAttachment.stencilLoadOp, "load");
  }
  assert.equal(d.passes.length, policies.length);
  await r.whenIdle(); r.dispose();
});

test("native attachment clears cover the attachment while geometry retains its scissor", async () => {
  const d = deviceSpy(), r = await createGpuAnimationRenderer(d, {depthFormat: "depth24plus-stencil8", sampleCount: 4});
  const mesh = await r.addMesh(gpu()), resolveTarget = {};
  const viewport = [1, 2, 30, 40, 0, 1], scissor = [4, 5, 6, 7];
  const policies = [
    {loadOp: "clear", depthLoadOp: "load", stencilLoadOp: "clear"},
    {loadOp: "load", depthLoadOp: "clear", stencilLoadOp: "load"},
  ];
  for (const policy of policies) r.render(frame([mesh], {
    ...policy, resolveTarget, viewport, scissor, clearAttachmentsBeforeScissor: true,
    clearColor: [.1, .2, .3, 1], clearDepth: .25, clearStencil: 5,
    storeOp: "discard", depthStoreOp: "discard", stencilStoreOp: "discard",
  }));
  assert.equal(d.passes.length, policies.length, "native clears require no rectangle-clear pass");
  for (const [index, pass] of d.passes.entries()) {
    const color = pass.descriptor.colorAttachments[0], depth = pass.descriptor.depthStencilAttachment;
    assert.equal(color.loadOp, policies[index].loadOp);
    assert.equal(depth.depthLoadOp, policies[index].depthLoadOp);
    assert.equal(depth.stencilLoadOp, policies[index].stencilLoadOp);
    assert.equal(color.storeOp, "discard");
    assert.equal(depth.depthStoreOp, "discard");
    assert.equal(depth.stencilStoreOp, "discard");
    assert.deepEqual(color.clearValue, {r: .1, g: .2, b: .3, a: 1});
    assert.equal(depth.depthClearValue, .25);
    assert.equal(depth.stencilClearValue, 5);
    assert.equal(color.resolveTarget, resolveTarget);
    assert.deepEqual(pass.viewport, viewport);
    assert.deepEqual(pass.scissor, scissor);
    assert.equal(pass.draws.length, 1, "only the requested geometry is drawn");
  }
  assert.ok(d.buffers.every(buffer => !buffer.label?.endsWith("/scissor-clear")));
  await r.whenIdle(); r.dispose();
});

test("scissor-clear prefixes store every attachment before the final pass discards it", async () => {
  const d = deviceSpy(), r = await createGpuAnimationRenderer(d, {depthFormat: "depth24plus-stencil8", sampleCount: 4});
  const resolveTarget = {};
  r.render(frame([], {resolveTarget, scissor: [4, 5, 6, 7], clearStencil: 5,
    storeOp: "discard", depthStoreOp: "discard", stencilStoreOp: "discard"}));
  assert.equal(d.passes.length, 2);
  const [clearPass, main] = d.passes;
  assert.equal(clearPass.descriptor.colorAttachments[0].storeOp, "store");
  assert.equal(clearPass.descriptor.depthStencilAttachment.depthStoreOp, "store");
  assert.equal(clearPass.descriptor.depthStencilAttachment.stencilStoreOp, "store");
  assert.equal(clearPass.descriptor.colorAttachments[0].resolveTarget, undefined);
  assert.deepEqual(clearPass.scissor, [4, 5, 6, 7]);
  assert.deepEqual(clearPass.stencilReferences, [5, 0]);
  assert.equal(clearPass.draws.length, 1);
  assert.equal(main.descriptor.colorAttachments[0].loadOp, "load");
  assert.equal(main.descriptor.depthStencilAttachment.depthLoadOp, "load");
  assert.equal(main.descriptor.depthStencilAttachment.stencilLoadOp, "load");
  assert.equal(main.descriptor.colorAttachments[0].storeOp, "discard");
  assert.equal(main.descriptor.depthStencilAttachment.depthStoreOp, "discard");
  assert.equal(main.descriptor.depthStencilAttachment.stencilStoreOp, "discard");
  assert.equal(main.descriptor.colorAttachments[0].resolveTarget, resolveTarget);
  await r.whenIdle(); r.dispose();
});

test("invalid attachment store and scissor-clear controls fail before GPU effects", async () => {
  const d = deviceSpy(), r = await createGpuAnimationRenderer(d, {depthFormat: "depth24plus-stencil8"});
  const effects = () => [d.buffers.length, d.pipelines.length, d.writes.length, d.passes.length, d.submissions.length, r.version];
  const before = effects();
  for (const field of ["storeOp", "depthStoreOp", "stencilStoreOp"])
    for (const value of [null, true, 1, "keep", ["discard"], {}]) {
      assert.throws(() => r.render(frame([], {[field]: value})), code("ANIMATION_RENDER_ATTACHMENT"));
      assert.deepEqual(effects(), before);
    }
  for (const value of [null, 1, "true", {}]) {
    assert.throws(() => r.render(frame([], {clearAttachmentsBeforeScissor: value})), code("ANIMATION_RENDER_ATTACHMENT"));
    assert.deepEqual(effects(), before);
  }
  r.render(frame([]));
  assert.equal(r.version, 1);
  await r.whenIdle(); r.dispose();
  const depthOnly = deviceSpy(), renderer = await createGpuAnimationRenderer(depthOnly);
  for (const stencilStoreOp of ["store", "discard"])
    assert.throws(() => renderer.render(frame([], {stencilStoreOp})), code("ANIMATION_RENDER_ATTACHMENT"));
  assert.equal(depthOnly.passes.length, 0);
  assert.equal(depthOnly.writes.length, 0);
  assert.equal(depthOnly.submissions.length, 0);
  renderer.dispose();
});
