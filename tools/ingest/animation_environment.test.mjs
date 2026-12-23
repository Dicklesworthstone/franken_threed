import assert from "node:assert/strict";
import test from "node:test";
import {
  animationEnvironmentShader,
  createGpuAnimationEnvironment,
  planAnimationEnvironment,
} from "./animation_environment.mjs";

const deferred = () => {
  let resolve, reject;
  const promise = new Promise((r, j) => {
    resolve = r;
    reject = j;
  });
  return { promise, resolve, reject };
};
const tick = () => new Promise((r) => setImmediate(r));
export function environmentGpu({ compilation, completion } = {}) {
  const textures = [],
    buffers = [],
    events = [],
    scopes = [],
    lost = deferred();
  let depth = 0,
    failTexture = 0;
  function texture(format = "rgba16float", width = 16, height = 8, layers = 1, usage = 4) {
    return {
      format,
      width,
      height,
      depthOrArrayLayers: layers,
      usage,
      dimension: "2d",
      sampleCount: 1,
      destroyed: 0,
      views: [],
      createView(d = {}) {
        const view = { texture: this, descriptor: d };
        this.views.push(view);
        return view;
      },
      destroy() {
        this.destroyed++;
      },
    };
  }
  const device = {
    limits: {
      maxTextureDimension2D: 4096,
      minUniformBufferOffsetAlignment: 256,
      maxBufferSize: 2 ** 26,
    },
    lost: lost.promise,
    queue: {
      writeBuffer(b, offset, bytes) {
        events.push(["write", new Uint8Array(bytes).slice()]);
      },
      submit(c) {
        events.push(["submit", c]);
      },
      onSubmittedWorkDone: () => completion?.promise ?? Promise.resolve(),
    },
    pushErrorScope(k) {
      depth++;
      events.push(["push", k]);
    },
    popErrorScope() {
      depth--;
      return scopes.shift() ?? Promise.resolve(null);
    },
    createTexture(d) {
      if (failTexture === textures.length + 1) throw new Error("texture allocation");
      const t = texture(d.format, d.size[0], d.size[1], d.size[2], d.usage);
      t.mipLevelCount = d.mipLevelCount;
      textures.push(t);
      return t;
    },
    createBuffer(d) {
      const b = {
        ...d,
        destroyed: 0,
        destroy() {
          this.destroyed++;
        },
      };
      buffers.push(b);
      return b;
    },
    createSampler(d) {
      return d;
    },
    createBindGroupLayout: (d) => d,
    createPipelineLayout: (d) => d,
    createShaderModule(d) {
      events.push(["shader", d]);
      return d;
    },
    createRenderPipelineAsync: (d) => compilation?.promise ?? Promise.resolve(d),
    createBindGroup(d) {
      events.push(["group", d]);
      return d;
    },
    createCommandEncoder: () => ({
      beginRenderPass(d) {
        events.push(["pass", d]);
        return {
          setPipeline() {},
          setViewport(...args) {
            events.push(["viewport", ...args]);
          },
          setBindGroup(...x) {
            events.push(["bind", ...x]);
          },
          draw(n) {
            events.push(["draw", n]);
          },
          end() {
            events.push(["end"]);
          },
        };
      },
      finish: () => ({}),
    }),
  };
  return {
    device,
    textures,
    buffers,
    events,
    scopes,
    lost,
    texture,
    get depth() {
      return depth;
    },
    set failTexture(v) {
      failTexture = v;
    },
  };
}
const small = { size: 8, diffuseSize: 2, lutSize: 4, samples: 32 };
test("plan has one immutable record per face/mip and a separate DFG pass", () => {
  const p = planAnimationEnvironment(small);
  assert.equal(p.levels, 4);
  assert.equal(p.passes.length, 31);
  assert.deepEqual(
    p.passes.slice(0, 6).map((x) => x.face),
    [0, 1, 2, 3, 4, 5],
  );
  assert.deepEqual(
    p.passes.filter((x) => x.face === 0 && x.kind === 0).map((x) => x.roughness),
    [0, 1 / 3, 2 / 3, 1],
  );
  assert.equal(p.textureBytes, (6 * (64 + 16 + 4 + 1) + 6 * 4 + 16) * 8);
  assert.equal(p.sampleWork, 6 * 64 + (6 * (16 + 4 + 1) + 6 * 4 + 16) * 32);
  assert.ok(Object.isFrozen(p) && Object.isFrozen(p.passes) && p.passes.every(Object.isFrozen));
  assert.equal(p.uniformBytes, 31 * 256);
  assert.equal(planAnimationEnvironment({ ...small, alignment: 16 }).stride, 32);
});
test("panorama reduction budgets partial cells and shares the LUT with resolved lobes", async () => {
  const g = environmentGpu(), source = g.texture("rgba16float", 2050, 1025);
  const base = planAnimationEnvironment();
  const work = base.sampleWork + 64 * 32 * 33 ** 2;
  assert.equal(planAnimationEnvironment({ panoramaHeight: 1024 }).sampleWork, base.sampleWork + 2048 * 1024);
  await assert.rejects(createGpuAnimationEnvironment(g.device, source, { maxSampleWork: work - 1 }),
    { code: "ANIMATION_ENVIRONMENT_LIMIT" });
  assert.equal(g.events.length, 0);
  const env = await createGpuAnimationEnvironment(g.device, source, { maxSampleWork: work });
  const { plan } = env;
  assert.equal(plan.sampleWork, work);
  assert.equal(plan.textureBytes, base.textureBytes);
  assert.equal(plan.grid, 32);
  assert.equal(g.textures.length, 3);
  assert.equal(plan.passes[0].kind, 3);
  assert.deepEqual(plan.passes.slice(-7).map(p => p.kind), [1, 1, 1, 1, 1, 1, 2]);
  assert.deepEqual(g.events.filter(e => e[0] === "viewport"), [["viewport", 0, 0, 64, 32, 0, 1]]);
  const bytes = new DataView(g.events.find(e => e[0] === "write")[1].buffer);
  const binds = g.events.filter(e => e[0] === "bind");
  const targets = g.events.filter(e => e[0] === "pass");
  for (const [i, p] of plan.passes.entries()) {
    const [, , group, [offset]] = binds[i];
    const integrated = p.kind === 1 || (p.kind === 0 && p.level >= 2);
    const tail = p.kind === 0 && p.level === 1;
    assert.equal(bytes.getUint32(offset + 28, true), tail ? plan.grid : 0);
    assert.equal(group.entries[3].resource.texture, tail ? env.brdfView.texture : source);
    if (tail) {
      assert.ok(p.tailStart >= 0.5 && p.tailStart < 1);
      assert.equal(bytes.getFloat32(offset + 24, true), Math.fround(p.tailStart));
    }
    assert.equal(bytes.getUint32(offset + 20, true), integrated || p.kind === 3 ? 32 : 0);
    assert.equal(group.entries[2].resource.texture, integrated ? env.brdfView.texture : source);
    assert.equal(targets[i][1].colorAttachments[0].view.texture, g.textures[Math.min(2, p.kind)]);
  }
  env.dispose();
  assert.ok(g.textures.every(t => t.destroyed === 1));
  assert.equal(source.destroyed, 0);
});
test("panorama grid rounds up to antipodal pairs or retains the original hemisphere sampler", () => {
  const p = planAnimationEnvironment({ panoramaHeight: 256, samples: 1025 });
  assert.equal(p.grid, 34);
  assert.equal(p.passes.at(-2).samples, 34 ** 2);
  assert.equal(p.passes.find(p => p.kind === 0 && p.level === 2).samples, 34 ** 2);
  assert.equal(p.passes.find(p => p.kind === 0 && p.level === 1).samples, 1025);
  assert.equal(planAnimationEnvironment({ panoramaHeight: 256, lutSize: 63 }).grid, 0);
  assert.equal(planAnimationEnvironment({ panoramaHeight: 32 }).grid, 0);
  for (const panoramaHeight of [0, 32])
    assert.ok(planAnimationEnvironment({ panoramaHeight }).passes.every(p => p.tailStart === undefined));
});

if (process.env.F3D_SURFACE_GPU === "1") test("a tiny HDR sun keeps its bright center without isolated glossy reflections", async () => {
  const { readFileSync } = await import("node:fs");
  const { launchChromeWebGpuSession } = await import("../../tests/e2e/webgpu_renderer/chrome_gpu_verify.mjs");
  const source = name => readFileSync(new URL(name, import.meta.url), "utf8");
  const url = code => "data:text/javascript;base64," + Buffer.from(code).toString("base64");
  const filter = source("./animation_environment.mjs").replace("./gpu_device_loss.mjs", url(source("./gpu_device_loss.mjs")));
  const chrome = await launchChromeWebGpuSession({ requireHardware: true });
  try {
    const result = await chrome.evaluate(`(async()=>{
      const {createGpuAnimationEnvironment}=await import("${url(filter)}");
      const {device:d,uncapturedErrors}=await window.__f3dGpuVerify.ensureDevice();
      const src=d.createTexture({format:"rgba16float",size:[1024,512],usage:6});
      // Red is a 2x2 light of radiance 16384 centered on +X. Green is a constant 0.5.
      const pixels=new Uint16Array(1024*512*4);
      for(let i=1;i<pixels.length;i+=4)pixels[i]=0x3800;
      for(let y=255;y<257;y++)for(let x=511;x<513;x++)pixels[(y*1024+x)*4]=0x7400;
      d.queue.writeTexture({texture:src},pixels,{bytesPerRow:8192},[1024,512]);
      const env=await createGpuAnimationEnvironment(d,src);
      const module=d.createShaderModule({code:\`
        @group(0) @binding(0) var sky:texture_cube<f32>;
        @group(0) @binding(1) var s:sampler;
        @group(0) @binding(2) var<storage,read_write> samples:array<vec2f>;
        @compute @workgroup_size(8,8) fn main(@builtin(global_invocation_id) id:vec3u){
          let p=(vec2f(id.xy)+0.5)/32.0-1.0;
          samples[id.x+id.y*64]=textureSampleLevel(sky,s,vec3f(1,-p.y,-p.x),1).rg;
        }\`});
      const pipe=d.createComputePipeline({layout:"auto",compute:{module,entryPoint:"main"}});
      const dst=d.createBuffer({size:32768,usage:132}),read=d.createBuffer({size:32768,usage:9});
      const group=d.createBindGroup({layout:pipe.getBindGroupLayout(0),entries:[
        {binding:0,resource:env.specularView},{binding:1,resource:env.sampler},{binding:2,resource:{buffer:dst}}]});
      const enc=d.createCommandEncoder(),pass=enc.beginComputePass();
      pass.setPipeline(pipe);pass.setBindGroup(0,group);pass.dispatchWorkgroups(8,8);pass.end();
      enc.copyBufferToBuffer(dst,0,read,0,32768);d.queue.submit([enc.finish()]);
      await read.mapAsync(GPUMapMode.READ);
      const data=new Float32Array(read.getMappedRange());
      let peak=0,far=0,greenError=0,energy=0;
      for(let i=0;i<4096;i++){
        peak=Math.max(peak,data[i*2]);energy+=data[i*2];
        greenError=Math.max(greenError,Math.abs(data[i*2+1]-0.5));
        if(Math.hypot((i%64+0.5)/32-1,((i>>6)+0.5)/32-1)>=0.25)far=Math.max(far,data[i*2]);
      }
      read.unmap();read.destroy();dst.destroy();src.destroy();env.dispose();
      return {peak,far,greenError,energy,uncapturedErrors};
    })()`);
    assert.deepEqual(result.uncapturedErrors, []);
    assert.ok(result.peak > 200 && result.far < 1 && result.greenError < 0.001, JSON.stringify(result));
    // A normalized GGX kernel at roughness 1/7 integrated over these
    // 4096 directions gives a sum of 2549 for the equivalent point source.
    assert.ok(Math.abs(result.energy / 2549 - 1) < 0.05, JSON.stringify(result));
  } finally { await chrome.close(); }
});
for (const options of [
  { size: 7 },
  { samples: 0 },
  { samples: 4097 },
  { maxTextureBytes: 1 },
  { maxSampleWork: 1 },
  { alignment: 48 },
  { lutSize: 1 },
  { diffuseSize: 0 },
])
  test("work/size limits reject rather than reducing quality " + JSON.stringify(options), () =>
    assert.throws(() => planAnimationEnvironment({ ...small, ...options }), {
      code: "ANIMATION_ENVIRONMENT_LIMIT",
    }),
  );
for (const cube of [false, true])
  test(
    (cube ? "cubemap" : "panorama") +
      " produces all irradiance/specular/LUT targets with distinct uniform ranges",
    async () => {
      const g = environmentGpu(),
        source = g.texture("rgba16float", 16, cube ? 16 : 8, cube ? 6 : 1),
        env = await createGpuAnimationEnvironment(g.device, source, small);
      assert.equal(env.mipLevelCount, 4);
      assert.equal(env.textureBytes, env.plan.textureBytes);
      assert.equal(g.textures.length, 3);
      assert.deepEqual(
        g.textures.map((t) => [t.width, t.depthOrArrayLayers, t.mipLevelCount, t.usage]),
        [
          [8, 6, 4, 20],
          [2, 6, 1, 20],
          [4, 1, 1, 20],
        ],
      );
      assert.equal(env.diffuseView.descriptor.dimension, "cube");
      assert.equal(env.specularView.descriptor.dimension, "cube");
      assert.equal(g.events.filter((e) => e[0] === "submit").length, 1);
      assert.equal(g.events.filter((e) => e[0] === "pass").length, 31);
      const writes = g.events.filter((e) => e[0] === "write");
      assert.equal(writes.length, 1);
      const bytes = new DataView(writes[0][1].buffer);
      for (const [i, p] of env.plan.passes.entries())
        assert.deepEqual(
          [
            bytes.getUint32(i * 256, true),
            bytes.getUint32(i * 256 + 4, true),
            bytes.getUint32(i * 256 + 8, true),
            bytes.getUint32(i * 256 + 12, true),
          ],
          [p.face, p.kind, p.samples, p.width],
        );
      assert.deepEqual(
        g.events.filter((e) => e[0] === "bind").map((e) => e[3][0]),
        Array.from({ length: 31 }, (_, i) => i * 256),
      );
      assert.equal(g.depth, 0);
      assert.equal(g.buffers[0].destroyed, 1);
      assert.equal(source.destroyed, 0);
      const input = g.events.find((e) => e[0] === "group")[1].entries;
      assert.equal(input[1].resource.addressModeU, cube ? "clamp-to-edge" : "repeat");
      assert.equal(input[2].resource.descriptor.dimension, cube ? "cube" : "2d");
      env.dispose();
      env.dispose();
      assert.equal(env.textureBytes, 0);
      assert.ok(g.textures.every((t) => t.destroyed === 1));
      assert.equal(source.destroyed, 0);
    },
  );
test("invalid source and options fail before any GPU effects", async () => {
  const g = environmentGpu();
  for (const source of [
    null,
    { ...g.texture(), sampleCount: 4 },
    g.texture("rgba8unorm-srgb"),
    g.texture("rgba16float", 16, 7),
    g.texture("rgba16float", 16, 8, 6),
    g.texture("rgba16float", 16, 8, 1, 16),
  ])
    await assert.rejects(createGpuAnimationEnvironment(g.device, source, small));
  await assert.rejects(
    createGpuAnimationEnvironment(g.device, g.texture(), { ...small, guessFlip: true }),
  );
  assert.equal(g.events.length, 0);
});
test("compilation scopes are closed while waiting and no texture exists until compilation succeeds", async () => {
  const compilation = deferred(),
    g = environmentGpu({ compilation }),
    pending = createGpuAnimationEnvironment(g.device, g.texture(), small);
  assert.equal(g.depth, 0);
  assert.equal(g.textures.length, 0);
  compilation.resolve({});
  const env = await pending;
  env.dispose();
});
test("compilation failure creates no owned GPU allocations", async () => {
  const compilation = deferred(),
    g = environmentGpu({ compilation }),
    pending = createGpuAnimationEnvironment(g.device, g.texture(), small),
    error = new Error("WGSL");
  compilation.reject(error);
  await assert.rejects(pending, (e) => e === error);
  assert.equal(g.textures.length + g.buffers.length, 0);
});
test("completion is awaited before returning views or retiring filter uniforms", async () => {
  const completion = deferred(),
    g = environmentGpu({ completion });
  let published = false;
  const pending = createGpuAnimationEnvironment(g.device, g.texture(), small).then((x) => {
    published = true;
    return x;
  });
  await tick();
  assert.equal(published, false);
  assert.equal(g.buffers[0].destroyed, 0);
  completion.resolve();
  const env = await pending;
  assert.equal(published, true);
  assert.equal(g.buffers[0].destroyed, 1);
  env.dispose();
});
test("partial allocation failure destroys only owned textures", async () => {
  const g = environmentGpu(),
    source = g.texture();
  g.failTexture = 2;
  await assert.rejects(
    createGpuAnimationEnvironment(g.device, source, small),
    /texture allocation/,
  );
  assert.equal(g.textures.length, 1);
  assert.equal(g.textures[0].destroyed, 1);
  assert.equal(source.destroyed, 0);
});
test("a failed filter scope rejects before compilation and the other scope settle", async () => {
  const compilation = deferred(),
    stalled = deferred(),
    g = environmentGpu({ compilation }),
    source = g.texture();
  g.scopes.push(Promise.resolve({ message: "filter refused" }), stalled.promise);
  const pending = createGpuAnimationEnvironment(g.device, source, small).catch((error) => error);
  const result = await Promise.race([pending, tick()]);
  stalled.reject(new Error("late scope"));
  compilation.reject(new Error("late compilation"));
  assert.equal(result?.code, "ANIMATION_ENVIRONMENT_GPU");
  assert.equal(g.depth, 0);
  assert.equal(g.textures.length, 0);
  assert.equal(source.destroyed, 0);
});
test("driver validation errors reject without publishing invalid environment views", async () => {
  const g = environmentGpu();
  g.scopes.push(
    Promise.resolve(null),
    Promise.resolve(null),
    Promise.resolve({ message: "invalid cube" }),
    Promise.resolve(null),
  );
  await assert.rejects(createGpuAnimationEnvironment(g.device, g.texture(), small), {
    code: "ANIMATION_ENVIRONMENT_GPU",
  });
  assert.ok(g.textures.every((t) => t.destroyed === 1));
  assert.equal(g.buffers[0].destroyed, 1);
  assert.equal(g.depth, 0);
});
test("abort promptly rejects unresolved compilation and ignores its late result", async () => {
  const compilation = deferred(),
    g = environmentGpu({ compilation }),
    c = new AbortController(),
    pending = createGpuAnimationEnvironment(g.device, g.texture(), { ...small, signal: c.signal });
  c.abort();
  await assert.rejects(pending, { name: "AbortError" });
  compilation.resolve({});
  await tick();
  assert.equal(g.textures.length, 0);
});
test("abort during queued work releases owned allocations without claiming GPU rollback", async () => {
  const completion = deferred(),
    g = environmentGpu({ completion }),
    c = new AbortController(),
    source = g.texture();
  const pending = createGpuAnimationEnvironment(g.device, source, { ...small, signal: c.signal });
  await tick();
  c.abort();
  await assert.rejects(pending, { name: "AbortError" });
  assert.ok(g.textures.every((t) => t.destroyed === 1));
  assert.equal(g.buffers[0].destroyed, 1);
  assert.equal(source.destroyed, 0);
  completion.resolve();
});
test("device loss before completion rejects; after publication invalidates and releases the environment", async () => {
  const completion = deferred(),
    g = environmentGpu({ completion }),
    pending = createGpuAnimationEnvironment(g.device, g.texture(), small);
  await tick();
  g.lost.resolve({ message: "lost" });
  await assert.rejects(pending, { code: "ANIMATION_ENVIRONMENT_LOST" });
  assert.ok(g.textures.every((t) => t.destroyed === 1));
  completion.resolve();
  const h = environmentGpu(),
    env = await createGpuAnimationEnvironment(h.device, h.texture(), small);
  h.lost.resolve({ message: "lost later" });
  await tick();
  assert.equal(env.failed, true);
  assert.equal(env.textureBytes, 0);
  env.dispose();
});
test("successful preparation releases its construction AbortSignal without owning caller lifetime", async () => {
  const c = new AbortController(),
    g = environmentGpu(),
    env = await createGpuAnimationEnvironment(g.device, g.texture(), {
      ...small,
      signal: c.signal,
    });
  c.abort();
  assert.equal(env.failed, false);
  assert.ok(env.textureBytes > 0);
  env.dispose();
});
test("shader profiles use explicit LOD, stable cube faces, correlated visibility and split-sum weighting", () => {
  for (const cube of [false, true]) {
    const shader = animationEnvironmentShader(cube);
    assert.doesNotMatch(shader, /SOURCE_DECLARATION|SOURCE_SAMPLE/);
    assert.match(shader, cube ? /texture_cube<f32>/ : /texture_2d<f32>/);
    assert.match(shader, /textureSampleLevel/);
    assert.doesNotMatch(shader, /textureSample\(/);
    assert.match(shader, /nl\*\(nv\+smith_v\)\/\(nl\*smith_v\+nv\*smith_l\)/);
    assert.match(shader, /info\.kind==2u/);
  }
  assert.match(animationEnvironmentShader(false), /atan2\(d.z,d.x\)/);
});
