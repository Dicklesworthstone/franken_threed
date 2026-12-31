import assert from "node:assert/strict";
import test from "node:test";
import {
  ANIMATION_OUTPUT_WGSL,
  ANIMATION_TONE_MAPPINGS,
  buildAnimationOutputWgsl,
  createGpuAnimationOutput,
} from "./animation_output.mjs";
import { LINEAR_SRGB_TO_DISPLAY_P3_MATRIX } from "./visual_preset.mjs";

test("automatic SDR P3 bounds only overflowing premultiplied coverage before transfer", () => {
  const outputColorMatrix = Float32Array.from(LINEAR_SRGB_TO_DISPLAY_P3_MATRIX);
  const options = { outputColorMatrix, autoExposure: true, contactSamples: 4 };
  const shader = buildAnimationOutputWgsl(options);
  const gamut = shader.indexOf("let p3=info.output_matrix*color;");
  const transfer = shader.indexOf("color=linear_to_srgb(color);", gamut);
  assert.ok(gamut > shader.indexOf("color/=alpha;") && transfer > gamut);
  const conversion = shader.slice(gamut, transfer);
  assert.match(conversion, /info.input_premultiplied != 0u && info.output_alpha == 1u && alpha < 1.0 && any\(p3 > vec3f\(1.0\)\)/);
  assert.ok(conversion.includes("info.output_matrix*min(color,vec3f(1.0))"));
  for (const patch of [{sourceOutput: true}, {format: "rgba16float"}, {outputColorSpace: "linear"},
    {outputColorMatrix: [1,0,0,0,1,0,0,0,1]}])
    assert.doesNotMatch(buildAnimationOutputWgsl({...options, ...patch}), /let p3=info.output_matrix/);
});

test("auto-exposed SDR applies the same highlight shoulder after ACES and AgX", () => {
  const studio = buildAnimationOutputWgsl({ autoExposure: true });
  for (const matrix of ["output_matrix", "from_rec2020"]) {
    assert.ok(studio.includes(`return f3d_sdr_shoulder(${matrix}*color);`));
  }
  for (const options of [{}, { autoExposure: true, sourceOutput: true },
    { autoExposure: true, extendedHdr: true, format: "rgba16float" }]) {
    const shader = buildAnimationOutputWgsl(options);
    assert.doesNotMatch(shader, /f3d_sdr_shoulder/);
    assert.ok(shader.includes("return clamp(output_matrix*color,vec3<f32>(0.0),vec3<f32>(1.0));"));
  }
});

const later = () => {
  let resolve, reject;
  const promise = new Promise((r, j) => {
    resolve = r;
    reject = j;
  });
  return { promise, resolve, reject };
};
const tick = () => new Promise((resolve) => setImmediate(resolve));
function gpu({ compilation, scopes = [], done } = {}) {
  const calls = [],
    lost = later(),
    buffers = [];
  let depth = 0,
    submitError = null;
  const device = {
    lost: lost.promise,
    queue: {
      writeBuffer(buffer, offset, data) {
        calls.push(["write", new Uint8Array(data).slice()]);
      },
      submit(commands) {
        calls.push(["submit", commands]);
        if (submitError) throw submitError;
      },
      onSubmittedWorkDone: () => done?.promise ?? Promise.resolve(),
    },
    pushErrorScope(kind) {
      depth++;
      calls.push(["push", kind]);
    },
    popErrorScope() {
      depth--;
      return scopes.shift() ?? Promise.resolve(null);
    },
    createShaderModule(value) {
      calls.push(["shader", value]);
      return value;
    },
    createBindGroupLayout: (value) => value,
    createPipelineLayout: (value) => value,
    createRenderPipelineAsync(value) {
      calls.push(["pipeline", value]);
      return compilation?.promise ?? Promise.resolve(value);
    },
    createBuffer(value) {
      const b = {
        ...value,
        destroyed: 0,
        destroy() {
          this.destroyed++;
        },
      };
      buffers.push(b);
      return b;
    },
    createBindGroup(value) {
      calls.push(["bind", value]);
      return value;
    },
    createCommandEncoder() {
      return {
        beginRenderPass(value) {
          calls.push(["pass", value]);
          return {
            setPipeline(v) {
              calls.push(["setPipeline", v]);
            },
            setBindGroup(...v) {
              calls.push(["setBind", ...v]);
            },
            draw(n) {
              calls.push(["draw", n]);
            },
            end() {
              calls.push(["end"]);
            },
          };
        },
        finish: () => ({}),
      };
    },
  };
  function texture(format = "rgba16float", width = 8, height = 4, usage = 4 | 16) {
    return {
      format,
      width,
      height,
      usage,
      dimension: "2d",
      sampleCount: 1,
      depthOrArrayLayers: 1,
      views: [],
      destroyed: 0,
      createView(desc) {
        const view = { texture: this, desc };
        this.views.push(view);
        return view;
      },
      destroy() {
        this.destroyed++;
      },
    };
  }
  return {
    device,
    calls,
    buffers,
    lost,
    texture,
    get depth() {
      return depth;
    },
    set submitError(v) {
      submitError = v;
    },
  };
}
for(const fault of ["limits","compile","upload","dispose"])test(`optional cloud grid handles ${fault} without publishing an invalid texture`,async()=>{
  const g=gpu(),d=g.device,grids=[];
  d.limits={maxBindingsPerBindGroup:fault==="limits"?12:13,maxTextureDimension2D:2048,
    maxSampledTexturesPerShaderStage:16,maxSamplersPerShaderStage:16};
  d.createRenderPipeline=d.createSampler=()=>({});
  d.createTexture=({label,format})=>{
    const t=g.texture(format);
    if(label==="Daylight noise")grids.push(t);
    return t;
  };
  d.queue.writeTexture=()=>{throw Error("optional upload failed");};
  const pass=await createGpuAnimationOutput(d,{contactSamples:1});
  const frame={source:g.texture(),target:g.texture("bgra8unorm"),contactDepth:g.texture("depth24plus"),
    contactProjection:[.5,0,.25,0,0],contactSky:new Float32Array(16)};
  const pending=later();
  let attempts=0;
  d.createRenderPipelineAsync=()=>{attempts++;return pending.promise;};
  pass.render(frame);
  assert.equal(g.depth,0);
  assert.equal(attempts,fault==="limits"?0:1);
  if(fault==="dispose")pass.dispose();
  if(fault==="compile")pending.reject(Error("optional pipeline failed"));
  else pending.resolve({});
  await tick();
  assert.deepEqual(grids.map(t=>t.destroyed),fault==="upload"?[1]:[]);
  if(!pass.disposed){
    pass.render(frame);await pass.whenIdle();
    assert.equal(pass.failed,false);
    assert.equal(g.calls.filter(([op])=>op==="submit").length,2);
    assert.equal(g.calls.filter(([op])=>op==="bind").length,1);
    pass.dispose();
  }
  assert.equal(pass.allocatedBytes,0);
});

test("allocates one 16-byte parameter block, no textures/samplers, and scopes never span async compilation", async () => {
  const compilation = later(),
    g = gpu({ compilation }),
    building = createGpuAnimationOutput(g.device);
  assert.equal(g.depth, 0);
  assert.equal(g.buffers.length, 0);
  compilation.resolve({});
  const output = await building;
  assert.equal(output.allocatedBytes, 16);
  assert.equal(g.buffers[0].usage, 72);
  const desc = g.calls.find((c) => c[0] === "pipeline")[1];
  assert.equal(desc.fragment.targets[0].blend, undefined);
  assert.equal(desc.layout.bindGroupLayouts[0].entries[0].texture.sampleType, "unfilterable-float");
  output.dispose();
  assert.equal(output.allocatedBytes, 0);
  assert.equal(g.buffers[0].destroyed, 1);
});

test('native half-float output preserves signed RGB and the pinned source sRGB exponent', async () => {
  const g = gpu(), out = await createGpuAnimationOutput(g.device,
    {format: 'rgba16float', outputColorSpace: 'srgb', sourceOutput: true});
  out.render({source: g.texture(), target: g.texture()});
  const shader = g.calls.find(call => call[0] === 'shader')[1].code;
  assert.match(shader, /var color=pixel.rgb;/);
  assert.match(shader, /vec3<f32>\(0\.41666\)/);
  assert.match(shader, /color=linear_to_srgb\(color\);/);
  assert.doesNotMatch(shader, /color=srgb_to_linear\(color\);/);
  assert.equal(g.calls.find(call => call[0] === 'pipeline')[1].fragment.targets[0].format, 'rgba16float');
  assert.equal(g.calls.filter(call => call[0] === 'submit').length, 1);
  out.dispose();
});

test('output primaries use an immutable column-major matrix after tone mapping and before transfer', async () => {
  const compilation = later(), g = gpu({compilation});
  const matrix = [0.8, 0.1, 0.05, 0.15, 0.85, 0.2, -0.02, 0.03, 0.75];
  const expected = matrix.map(Math.fround);
  const building = createGpuAnimationOutput(g.device, {
    format: 'rgba16float', outputColorMatrix: matrix, sourceOutput: true,
    toneMapping: 'reinhard', exposure: 2,
  });
  matrix.fill(4);
  compilation.resolve({});
  const out = await building, source = g.texture(), target = g.texture();
  out.render({source, target});
  out.render({source, target, exposure: 3});
  assert.deepEqual(out.outputColorMatrix, expected);
  assert.ok(Object.isFrozen(out.outputColorMatrix));
  assert.equal(out.allocatedBytes, 64);
  const shader = g.calls.find(call => call[0] === 'shader')[1].code;
  assert.match(shader, /output_matrix: mat3x3<f32>/);
  const tone = shader.indexOf('color=tone_map(color);');
  const gamut = shader.indexOf('color=info.output_matrix*color;');
  const transfer = shader.indexOf('color=linear_to_srgb(color);');
  const premultiply = shader.indexOf('color*=alpha;');
  assert.ok(tone < gamut && gamut < transfer && transfer < premultiply);
  for (const [index, [, bytes]] of g.calls.filter(call => call[0] === 'write').entries()) {
    assert.equal(bytes.byteLength, 64);
    const view = new DataView(bytes.buffer);
    assert.equal(view.getFloat32(0, true), index + 2);
    for (let column = 0; column < 3; column++) {
      assert.deepEqual([0, 1, 2].map(row => view.getFloat32(16 + column * 16 + row * 4, true)),
        expected.slice(column * 3, column * 3 + 3));
      assert.equal(view.getUint32(28 + column * 16, true), 0, 'mat3 column padding stays initialized');
    }
  }
  const pipeline = g.calls.find(call => call[0] === 'pipeline')[1];
  assert.equal(pipeline.layout.bindGroupLayouts[0].entries[1].buffer.minBindingSize, 64);
  assert.equal(g.calls.find(call => call[0] === 'bind')[1].entries[1].resource.size, 64);
  assert.deepEqual(g.calls.filter(call => ['write', 'submit'].includes(call[0])).map(call => call[0]),
    ['write', 'submit', 'write', 'submit']);
  out.dispose(); assert.equal(out.allocatedBytes, 0);
});

test('linear output can convert primaries without applying an output transfer', async () => {
  const g = gpu(), out = await createGpuAnimationOutput(g.device, {
    outputColorSpace: 'linear', outputColorMatrix: new Float32Array([1, 0, 0, 0, 1, 0, 0, 0, 1]),
  });
  const shader = g.calls.find(call => call[0] === 'shader')[1].code;
  assert.match(shader, /color=info.output_matrix\*color;/);
  assert.doesNotMatch(shader, /color=linear_to_srgb\(color\);/);
  out.dispose();
});

test('invalid output matrices fail before allocating or compiling GPU resources', async () => {
  for (const matrix of [[1, 0, 0], new Array(9), [...Array(8).fill(0), Infinity],
    [...Array(8).fill(0), 1e100], [...Array(8).fill(0), '1'], new DataView(new ArrayBuffer(36))]) {
    const g = gpu();
    await assert.rejects(createGpuAnimationOutput(g.device, {outputColorMatrix: matrix}),
      {code: 'ANIMATION_OUTPUT_COLOR_SPACE'});
    assert.equal(g.calls.length, 0);
  }
});

for (const [id, toneMapping] of ANIMATION_TONE_MAPPINGS.entries())
  test(`${toneMapping}: uploads frame-selected exposure, mode and alpha conventions`, async () => {
    const g = gpu(),
      out = await createGpuAnimationOutput(g.device, { format: "rgba8unorm" }),
      source = g.texture(),
      target = g.texture("rgba8unorm");
    out.render({
      source,
      target,
      toneMapping,
      exposure: 2.5,
      inputAlpha: "straight",
      outputAlpha: "opaque",
    });
    await out.whenIdle();
    const bytes = g.calls.find((c) => c[0] === "write")[1],
      v = new DataView(bytes.buffer);
    assert.deepEqual(
      [v.getFloat32(0, true), v.getUint32(4, true), v.getUint32(8, true), v.getUint32(12, true)],
      [2.5, id, 0, 2],
    );
    assert.equal(out.version, 1);
    assert.equal(g.calls.filter((c) => c[0] === "draw").length, 1);
    assert.equal(g.depth, 0);
    out.dispose();
    assert.equal(source.destroyed, 0);
    assert.equal(target.destroyed, 0);
  });
test("same source reuses binding, snapshots uniforms, submits each use before the next write", async () => {
  const g = gpu(),
    config = { format: "bgra8unorm", toneMapping: "agx", exposure: 3 },
    out = await createGpuAnimationOutput(g.device, config);
  config.exposure = 40;
  config.toneMapping = "bad";
  const source = g.texture(),
    target = g.texture("bgra8unorm");
  out.render({ source, target });
  out.render({ source, target, exposure: 4 });
  await out.whenIdle();
  assert.equal(source.views.length, 1);
  assert.equal(g.calls.filter((c) => c[0] === "bind").length, 1);
  assert.deepEqual(
    g.calls.filter((c) => ["write", "submit"].includes(c[0])).map((c) => c[0]),
    ["write", "submit", "write", "submit"],
  );
  const writes = g.calls.filter((c) => c[0] === "write");
  assert.equal(new DataView(writes[0][1].buffer).getFloat32(0, true), 3);
  assert.equal(new DataView(writes[1][1].buffer).getFloat32(0, true), 4);
  out.render({ source: g.texture(), target });
  assert.equal(g.calls.filter((c) => c[0] === "bind").length, 2);
  out.dispose();
});
test("only normalized premultiplied output can bypass tone mapping at zero coverage", () => {
  const guard = "info.input_premultiplied != 0u && info.output_alpha == 1u && alpha == 0.0";
  for (const options of [{}, {format: "rgba8unorm-srgb", localExposure: true, autoExposure: true}]) {
    const code = buildAnimationOutputWgsl(options);
    assert.ok(code.indexOf(guard) > code.indexOf("let alpha=clamp(pixel.a"));
    assert.ok(code.indexOf(guard) < code.indexOf("color=tone_map(color"));
  }
  for (const options of [{format: "rgba16float"}, {contactSamples: 1}, {contactSamples: 4, quadContact: true}])
    assert.ok(!buildAnimationOutputWgsl(options).includes(guard));
});

test("sRGB output applies transfer before premultiplication and compensates hardware transfer", async () => {
  for (const format of ["rgba8unorm", "bgra8unorm-srgb"]) {
    const g = gpu(),
      out = await createGpuAnimationOutput(g.device, { format });
    const code = g.calls.find((c) => c[0] === "shader")[1].code;
    assert.ok(code.indexOf("color=linear_to_srgb(color);") < code.indexOf("color*=alpha;"));
    assert.equal(code.includes("color=srgb_to_linear(color);"), format.endsWith("-srgb"));
    if (format.endsWith("-srgb"))
      assert.ok(code.indexOf("color*=alpha;") < code.indexOf("color=srgb_to_linear(color);"));
    const target = g.texture(format.replace("-srgb", ""));
    out.render({ source: g.texture(), target });
    assert.equal(target.views[0].desc.format, format);
    out.dispose();
  }
});
test("linear output preserves HDR range for none and emits no transfer instructions", async () => {
  const g = gpu(),
    out = await createGpuAnimationOutput(g.device, {
      format: "rgba16float",
      outputColorSpace: "linear",
      outputAlpha: "straight",
    });
  const code = g.calls.find((c) => c[0] === "shader")[1].code;
  assert.ok(!code.includes("color=linear_to_srgb(color);"));
  assert.match(code, /info.mode == 0u\) \{ return input_color;/);
  out.render({ source: g.texture(), target: g.texture() });
  await out.whenIdle();
  out.dispose();
});
for (const config of [
  { exposure: -1 },
  { exposure: Infinity },
  { exposure: 65505 },
  { toneMapping: "custom" },
  { inputAlpha: "opaque" },
  { outputAlpha: "guess" },
  { format: "rgb10a2uint" },
  { format: "rgba8unorm-srgb", outputColorSpace: "linear" },
  { surprise: true },
])
  test(
    "rejects unsupported configuration before GPU effects: " + JSON.stringify(config),
    async () => {
      const g = gpu();
      await assert.rejects(createGpuAnimationOutput(g.device, config), AnimationError);
      assert.equal(g.calls.length, 0);
    },
  );
const AnimationError = (error) => error.name === "AnimationOutputError";
test("bad extents, usage, sample counts, array textures, encoded inputs, feedback and overrides have no GPU effects", async () => {
  const g = gpu(),
    out = await createGpuAnimationOutput(g.device, { format: "rgba8unorm" });
  const invalid = [
    () => ({ source: g.texture("rgba16float", 7), target: g.texture("rgba8unorm") }),
    () => ({ source: g.texture("rgba16float", 8, 4, 16), target: g.texture("rgba8unorm") }),
    () => ({ source: { ...g.texture(), sampleCount: 4 }, target: g.texture("rgba8unorm") }),
    () => ({ source: { ...g.texture(), depthOrArrayLayers: 2 }, target: g.texture("rgba8unorm") }),
    () => ({ source: g.texture("rgba8unorm-srgb"), target: g.texture("rgba8unorm") }),
    () => {
      const a = g.texture("rgba8unorm");
      return { source: a, target: a };
    },
    () => ({ source: g.texture(), target: g.texture("rgba16float") }),
    () => ({ source: g.texture(), target: g.texture("rgba8unorm"), exposure: NaN }),
    () => ({ source: g.texture(), target: g.texture("rgba8unorm"), toneMapping: "missing" }),
    () => ({ source: g.texture(), target: g.texture("rgba8unorm"), scale: 0.5 }),
  ];
  for (const build of invalid) {
    const before = g.calls.length;
    assert.throws(() => out.render(build()), AnimationError);
    assert.equal(g.calls.length, before);
    assert.equal(out.version, 0);
    assert.equal(out.failed, false);
  }
  out.render({ source: g.texture(), target: g.texture("rgba8unorm") });
  await out.whenIdle();
  out.dispose();
});
test("deferred driver validation is cumulative and terminal, including prior submissions", async () => {
  const first = later(),
    scopes = [],
    g = gpu({ scopes }),
    out = await createGpuAnimationOutput(g.device, { format: "rgba8unorm" });
  scopes.push(first.promise, Promise.resolve(null));
  const source = g.texture(),
    target = g.texture("rgba8unorm");
  out.render({ source, target });
  out.render({ source, target });
  first.resolve({ message: "invalid output" });
  await assert.rejects(out.whenIdle(), { code: "ANIMATION_OUTPUT_GPU" });
  assert.equal(out.failed, true);
  assert.equal(out.allocatedBytes, 0);
  assert.throws(() => out.render({ source, target }), { code: "ANIMATION_OUTPUT_GPU" });
  assert.equal(g.depth, 0);
  out.dispose();
});
test("synchronous submit failure cannot acknowledge a successful frame", async () => {
  const g = gpu(),
    out = await createGpuAnimationOutput(g.device),
    error = new Error("submit failed");
  g.submitError = error;
  assert.throws(
    () => out.render({ source: g.texture(), target: g.texture("bgra8unorm") }),
    (e) => e === error,
  );
  assert.equal(out.failed, true);
  assert.equal(out.version, 0);
  await assert.rejects(out.whenIdle(), (e) => e === error);
  out.dispose();
});
test("OOM during parameter allocation releases the owned buffer", async () => {
  const scopes = [
      Promise.resolve(null),
      Promise.resolve(null),
      Promise.resolve(null),
      Promise.resolve({ message: "OOM" }),
    ],
    g = gpu({ scopes });
  await assert.rejects(createGpuAnimationOutput(g.device), { code: "ANIMATION_OUTPUT_GPU" });
  assert.equal(g.buffers[0].destroyed, 1);
});
test("pipeline failure creates no owned buffers", async () => {
  const c = later(),
    g = gpu({ compilation: c }),
    error = new Error("compile");
  const pending = createGpuAnimationOutput(g.device);
  c.reject(error);
  await assert.rejects(pending, (e) => e === error);
  assert.equal(g.buffers.length, 0);
});
test("initialization abort rejects promptly and ignores late pipeline resolution", async () => {
  const c = later(),
    g = gpu({ compilation: c }),
    controller = new AbortController();
  const pending = createGpuAnimationOutput(g.device, { signal: controller.signal });
  controller.abort();
  await assert.rejects(pending, { name: "AbortError" });
  c.resolve({});
  await tick();
  assert.equal(g.buffers.length, 0);
  const aborted = new AbortController();
  aborted.abort();
  const fresh = gpu();
  await assert.rejects(createGpuAnimationOutput(fresh.device, { signal: aborted.signal }));
  assert.equal(fresh.calls.length, 0);
});
test("device loss rejects pending compilation and pending completion without waiting for either", async () => {
  const c = later(),
    g = gpu({ compilation: c }),
    pending = createGpuAnimationOutput(g.device);
  g.lost.resolve({ message: "lost" });
  await assert.rejects(pending, { code: "ANIMATION_OUTPUT_DEVICE_LOST" });
  c.resolve({});
  const done = later(),
    h = gpu({ done }),
    out = await createGpuAnimationOutput(h.device);
  out.render({ source: h.texture(), target: h.texture("bgra8unorm") });
  const waiting = out.whenIdle();
  h.lost.resolve({ message: "lost later" });
  await assert.rejects(waiting, { code: "ANIMATION_OUTPUT_DEVICE_LOST" });
  assert.equal(out.allocatedBytes, 0);
  assert.equal(h.buffers[0].destroyed, 1);
  out.dispose();
});
test("disposal rejects pending waits, is idempotent and leaves borrowed textures live", async () => {
  const done = later(),
    g = gpu({ done }),
    out = await createGpuAnimationOutput(g.device),
    source = g.texture(),
    target = g.texture("bgra8unorm");
  out.render({ source, target });
  const waiting = out.whenIdle();
  out.dispose();
  out.dispose();
  await assert.rejects(waiting, { code: "ANIMATION_OUTPUT_DISPOSED" });
  assert.equal(g.buffers[0].destroyed, 1);
  assert.equal(source.destroyed + target.destroyed, 0);
  assert.throws(() => out.render({ source, target }), { code: "ANIMATION_OUTPUT_DISPOSED" });
});
test("source getters cannot reenter or dispose the pass while preparing a frame", async () => {
  const g = gpu(),
    out = await createGpuAnimationOutput(g.device),
    frame = {
      get source() {
        out.dispose();
        return g.texture();
      },
      target: g.texture("bgra8unorm"),
    };
  assert.throws(() => out.render(frame), { code: "ANIMATION_OUTPUT_REENTRANT" });
  assert.equal(out.disposed, false);
  assert.equal(out.failed, false);
  out.dispose();
});
test("WGSL exposes every pinned operator and uses exact texel loads, no filter or alpha mapping", () => {
  assert.match(ANIMATION_OUTPUT_WGSL, /textureLoad\(source,vec2<i32>\(position.xy\),0\)/);
  assert.doesNotMatch(ANIMATION_OUTPUT_WGSL, /textureSample/);
  assert.match(ANIMATION_OUTPUT_WGSL, /if \(alpha>0.0\)/);
  for (const constant of [
    "0.59719",
    "0.0245786",
    "0.983729",
    "0.6274",
    "0.856627153315983",
    "12.47393",
    "4.026069",
    "0.76",
  ])
    assert.ok(ANIMATION_OUTPUT_WGSL.includes(constant));
});

for (const stage of ["push", "pop"]) test("output preserves an outer scope on failed " + stage, async () => {
  const g = gpu(), d = g.device, out = await createGpuAnimationOutput(d);
  const error = Error(stage), push = d.pushErrorScope, pop = d.popErrorScope;
  push("validation");
  if (stage === "push") d.pushErrorScope = kind => {
    if (kind === "validation") throw error;
    push(kind);
  };
  else d.popErrorScope = () => {
    const pending = pop();
    if (g.depth === 2) throw error;
    return pending;
  };
  const frame = {source:g.texture(), target:g.texture("bgra8unorm")};
  assert.throws(() => out.render(frame), e => e === error);
  assert.equal(g.depth, 1);
  assert.equal(out.version, 0);
  assert.equal(g.calls.filter(([kind]) => kind === "submit").length, Number(stage === "pop"));
  await assert.rejects(out.whenIdle(), e => e === error);
  assert.equal(g.buffers[0].destroyed, 1);
  await pop(); out.dispose();
});

test("submitted timestamp validation outlives output replacement and still reports GPU errors", async () => {
  for (const error of [null, { message: "invalid output" }]) {
    const scopes = [], scope = later(), g = gpu({ scopes });
    const out = await createGpuAnimationOutput(g.device);
    let validation;
    scopes.push(scope.promise);
    out.render({ source: g.texture(), target: g.texture("bgra8unorm"),
      timestamp: { writes() {}, validate(work) { validation = work; } } });
    const waiting = out.whenValidated();
    out.dispose();
    await assert.rejects(waiting, { code: "ANIMATION_OUTPUT_DISPOSED" });
    scope.resolve(error);
    if (error) await assert.rejects(validation, { code: "ANIMATION_OUTPUT_GPU" });
    else await assert.doesNotReject(validation);
  }
});

test("the output timestamp writer runs outside the output owner's device scopes", async () => {
  const g = gpu(), out = await createGpuAnimationOutput(g.device), depths = [];
  g.device.pushErrorScope("validation");
  out.render({source:g.texture(),target:g.texture("bgra8unorm"),
    timestamp:{writes(){depths.push(g.depth);},validate(){depths.push(g.depth);}}});
  await out.whenIdle(); out.dispose();
  assert.deepEqual(depths, [1, 1]);
  await g.device.popErrorScope();
});

test("pipeline validation failure releases preparation while compilation and another scope stall", async () => {
  const compilation = later(), validation = later(), memory = later();
  const g = gpu({compilation, scopes: [validation.promise, memory.promise]});
  const building = createGpuAnimationOutput(g.device);
  assert.equal(g.depth, 0);
  memory.resolve({message: "output pipeline out of memory"});
  await assert.rejects(building, /output pipeline out of memory/);
  assert.equal(g.buffers.length, 0);
  compilation.reject(Error("late compilation failure")); validation.resolve(null);
  await tick();
});

test("a later invalid frame stops prior validation and idle waits even when the queue stalls", async () => {
  const scopes = [], first = later(), sibling = later(), done = later();
  const g = gpu({scopes, done}), out = await createGpuAnimationOutput(g.device);
  const frame = {source: g.texture(), target: g.texture("bgra8unorm")};
  scopes.push(first.promise); out.render(frame);
  const validating = out.whenValidated(), idle = out.whenIdle();
  scopes.push(sibling.promise, Promise.resolve({message: "invalid second frame"})); out.render(frame);
  await Promise.all([validating, idle].map(wait => assert.rejects(wait, /invalid second frame/)));
  assert.equal(out.version, 2);
  assert.equal(g.buffers[0].destroyed, 1);
  first.resolve(null); sibling.resolve(null); done.resolve();
  await tick(); assert.equal(g.buffers[0].destroyed, 1);
});

test("replacing many output passes shares one native device loss reaction", async () => {
  const g = gpu(), lost = g.device.lost;
  let subscriptions = 0;
  g.device.lost = {then(yes, no) { subscriptions++; return lost.then(yes, no); }};
  for (let i = 0; i < 16; i++) {
    const out = await createGpuAnimationOutput(g.device);
    out.render({source: g.texture(), target: g.texture("bgra8unorm")});
    await out.whenIdle(); out.dispose();
  }
  assert.equal(subscriptions, 1);
  g.lost.resolve({message: "late loss"}); await tick();
  assert.ok(g.buffers.every(buffer => buffer.destroyed === 1));
});
