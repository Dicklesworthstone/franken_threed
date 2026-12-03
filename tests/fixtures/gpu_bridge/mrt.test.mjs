import assert from "node:assert/strict";
import {readFile} from "node:fs/promises";
import {test} from "node:test";

// These recording-device tests execute the production decoder; real GPU output
// is checked separately by the MRT browser case.
const dataUrl = source => "data:text/javascript;base64," + Buffer.from(source).toString("base64");
const memory = await readFile(new URL("./memory_transport.js", import.meta.url), "utf8");
const source = await readFile(new URL("./bridge_runtime.js", import.meta.url), "utf8");
const {WebGpuBridgeHost} = await import(dataUrl(
  "const GPUShaderStage={VERTEX:1,FRAGMENT:2,COMPUTE:4};\n" +
  source.replace('"./memory_transport.js"', JSON.stringify(dataUrl(memory))) + "\n//# sourceURL=f3d-mrt-bridge.js\n",
));
const SHADER = new TextEncoder().encode("recording-device shader");
const bits = value => new Uint32Array(new Float32Array([value]).buffer)[0];
function packet(commands, payload = SHADER) {
  const bytes = new Uint8Array(16 + commands.reduce((size, [, fields]) => size + 2 + 4 * fields.length, 0) + payload.length);
  const view = new DataView(bytes.buffer);
  view.setUint32(0, 0x50443346, true); view.setUint16(4, 1, true);
  view.setUint32(8, commands.length, true); view.setUint32(12, payload.length, true);
  let cursor = 16;
  for (const [opcode, fields] of commands) {
    view.setUint16(cursor, opcode, true); cursor += 2;
    for (const field of fields) { view.setUint32(cursor, field, true); cursor += 4; }
  }
  bytes.set(payload, cursor); return bytes;
}
const targets = [[2, 15], [1, 9]];
function pipeline({sampleCount = 1, depth = true, depthWrite = true, colors = targets} = {}) {
  return [36, [100, 0, SHADER.length, colors.length, 1, 1, 32, 20,
    depth ? 4 : 0, depth && depthWrite ? 1 : 0, depth ? 2 : 0, 2, 0, sampleCount, ...colors.flat()]];
}
function bundle({colors = [2, 1], drawCount = 2, offset = 0, stride = 256} = {}) {
  return [38, [42, 100, 2, 3, offset, 1, colors.length, drawCount, stride, ...colors]];
}
function pass({vertices = 3, fresh = true, depth = true, readOnly = false, depthLoad = 0, offset = 0,
  colors = [{id: 10}, {id: 20}]} = {}) {
  return [37, [fresh ? 1 : 0, colors.length, 100, 2, vertices, offset, 1, depth ? 99 : 0,
    depth ? depthLoad | (readOnly ? 1 << 16 : 0) : 0, bits(1),
    ...colors.flatMap(({id, kind = 0, load = 0, store = 0, clear = [.25, .5, .75, 1], resolve = 0}) =>
      [kind | load << 8 | store << 16, id, ...clear.map(bits), resolve])]];
}
const executeBundles = [8, [1, 42]];
function fixture({sampleCount = 1} = {}) {
  const host = new WebGpuBridgeHost(), events = [], pipelines = [], passes = [], bundles = [], scopes = [], validationResults = [];
  for (const [id, size, usage] of [[1, 1024, 64], [2, 80, 32], [3, 64, 16], [4, 32, 256]]) {
    host.buffers.set(id, {id, size, usage, mapState: "unmapped"});
  }
  for (const [id, format, samples] of [[10, "rgba8unorm", sampleCount], [20, "bgra8unorm", sampleCount],
    [11, "rgba8unorm", 1], [21, "bgra8unorm", 1], [99, "depth32float", sampleCount]]) {
    host.textures.set(id, {id, format, sampleCount: samples, width: 64, height: 64, mipLevelCount: 1,
      depthOrArrayLayers: 1, usage: 16, createView() { return {id}; }});
  }
  const encoder = kind => {
    let boundPipeline = false, uniform = false, vertex = false;
    const check = () => assert.ok(boundPipeline && uniform && vertex, "draw must restore pipeline, uniforms and vertices after bundles");
    return {
      setPipeline(value) { boundPipeline = true; events.push([kind + ":pipeline", value]); },
      setBindGroup(index, group, offsets) { uniform = true; events.push([kind + ":bind", ...offsets]); },
      setVertexBuffer() { vertex = true; events.push([kind + ":vertex"]); },
      setIndexBuffer(buffer, format, offset, size) { events.push([kind + ":index", buffer.id, format, offset, size]); },
      draw(...args) { check(); events.push([kind + ":draw", ...args]); },
      drawIndexed(...args) { check(); events.push([kind + ":indexed", ...args]); },
      drawIndirect(buffer, offset) { check(); events.push([kind + ":indirect", buffer.id, offset]); },
      drawIndexedIndirect(buffer, offset) { check(); events.push([kind + ":indexed-indirect", buffer.id, offset]); },
      executeBundles(values) { events.push(["execute", values.length]); boundPipeline = uniform = vertex = false; },
      end() { events.push(["end"]); }, finish() { return {}; },
    };
  };
  host.device = {
    limits: {minUniformBufferOffsetAlignment: 256, maxColorAttachments: 4}, lost: new Promise(() => {}),
    pushErrorScope(kind) { scopes.push(kind); },
    popErrorScope() { return Promise.resolve(scopes.pop() === "validation" ? validationResults.shift() ?? null : null); },
    createShaderModule: descriptor => ({descriptor}), createBindGroupLayout: descriptor => ({descriptor}),
    createPipelineLayout: descriptor => ({descriptor}), createBindGroup: descriptor => ({descriptor}),
    createRenderPipeline(descriptor) { pipelines.push(descriptor); return {descriptor}; },
    createRenderBundleEncoder(descriptor) { bundles.push(descriptor); return encoder("bundle"); },
    createCommandEncoder() { return {
      beginRenderPass(descriptor) { passes.push(descriptor); return encoder("pass"); }, finish() { return {}; },
    }; },
    queue: {submit() { events.push(["submit"]); }},
  };
  return {host, events, pipelines, passes, bundles, scopes, validationResults};
}

for (const depth of [false, true]) for (const sampleCount of [1, 4]) {
  test("MRT pipeline ordered formats/write masks: depth=" + depth + ", samples=" + sampleCount, async () => {
    const f = fixture({sampleCount});
    await f.host.executePacket(packet([pipeline({depth, sampleCount})]));
    const descriptor = f.pipelines[0], record = f.host.pipelines.get(100);
    assert.deepEqual(descriptor.fragment.targets, [{format: "rgba8unorm", writeMask: 15}, {format: "bgra8unorm", writeMask: 9}]);
    assert.equal(descriptor.fragment.entryPoint, "fs_main");
    assert.equal(descriptor.multisample.count, sampleCount);
    assert.equal(descriptor.depthStencil?.format, depth ? "depth32float" : undefined);
    assert.equal(descriptor.depthStencil?.depthWriteEnabled, depth ? true : undefined);
    assert.deepEqual(descriptor.primitive, {topology: "triangle-list", cullMode: "back", frontFace: "ccw"});
    assert.equal(record.hasDepth, depth); assert.equal(record.uniformSize, 32);
    assert.deepEqual(record.colorFormats, ["rgba8unorm", "bgra8unorm"]);
  });
}

test("MRT preserves per-color ops/resolves and direct state after a batch bundle", async () => {
  const f = fixture({sampleCount: 4});
  const colors = [{id: 10, load: 1, resolve: 11}, {id: 20, store: 1, resolve: 21, clear: [1, .75, .5, .25]}];
  await f.host.executePacket(packet([pipeline({sampleCount: 4}), bundle(),
    pass({colors}), executeBundles, pass({colors, fresh: false})]));
  assert.equal(f.passes.length, 1);
  assert.deepEqual(f.passes[0].colorAttachments, [
    {view: {id: 10}, loadOp: "load", storeOp: "store", resolveTarget: {id: 11}},
    {view: {id: 20}, loadOp: "clear", storeOp: "discard", clearValue: [1, .75, .5, .25], resolveTarget: {id: 21}},
  ]);
  assert.equal(f.passes[0].depthStencilAttachment.depthLoadOp, "clear");
  assert.deepEqual(f.bundles[0], {colorFormats: ["rgba8unorm", "bgra8unorm"], sampleCount: 4,
    depthStencilFormat: "depth32float", depthReadOnly: false, stencilReadOnly: true});
  assert.deepEqual(f.events.filter(event => event[0] === "bundle:bind").map(event => event[1]), [0, 256]);
  assert.equal(f.events.filter(event => event[0] === "pass:pipeline").length, 2);
  assert.equal(f.events.filter(event => event[0] === "pass:vertex").length, 2);
  assert.equal(f.host.lastRenderTargetId, 11);
});

test("MRT clear-only pass has no implicit depth and records every color attachment", async () => {
  const f = fixture();
  await f.host.executePacket(packet([pass({vertices: 0, depth: false,
    colors: [{id: 10, load: 2, store: 1}, {id: 20, load: 1}]})]));
  assert.equal(f.passes[0].depthStencilAttachment, undefined);
  assert.deepEqual(f.passes[0].colorAttachments.map(value => [value.loadOp, value.storeOp]),
    [["clear", "discard"], ["load", "store"]]);
  assert.equal(f.host.lastRenderTargetId, 10);
});

test("MRT read-only depth and attachment changes preserve distinct pass boundaries", async () => {
  const f = fixture();
  await f.host.executePacket(packet([pipeline({depthWrite: false}), bundle(),
    pass({readOnly: true, depthLoad: 1}), executeBundles,
    pass({fresh: false, readOnly: true, depthLoad: 1, colors: [{id: 11}, {id: 21}]})]));
  assert.equal(f.passes.length, 2);
  assert.deepEqual(f.passes[0].depthStencilAttachment, {view: {id: 99}, depthReadOnly: true});
  assert.equal(f.bundles[0].depthReadOnly, true);
});

test("MRT routes instanced, indexed, indirect and indexed-indirect draws through the existing issuer", async () => {
  const f = fixture();
  const draw = () => pass({fresh: false});
  await f.host.executePacket(packet([pipeline(), bundle(), pass({vertices: 0}), executeBundles,
    [11, [4, 1, 7]], draw(),
    [31, [3, 0, 0, 0, 64, 0, 2, 1, -1, 3]], draw(),
    [34, [4, 0, 0]], pass({vertices: 0, fresh: false}),
    [35, [3, 0, 0, 0, 64, 0, 4, 0, 0]], pass({vertices: 0, fresh: false}),
  ]));
  assert.ok(f.events.some(event => JSON.stringify(event) === JSON.stringify(["pass:draw", 3, 4, 1, 7])));
  assert.ok(f.events.some(event => JSON.stringify(event) === JSON.stringify(["pass:indexed", 3, 2, 1, -1, 3])));
  assert.ok(f.events.some(event => JSON.stringify(event) === JSON.stringify(["pass:indirect", 4, 0])));
  assert.ok(f.events.some(event => JSON.stringify(event) === JSON.stringify(["pass:indexed-indirect", 4, 0])));
  assert.equal(f.events.filter(event => event[0] === "pass:index").length, 2);
});

test("MRT borrows a canvas once per packet and retains attachment order", async () => {
  const f = fixture();
  let borrows = 0;
  const context = {getCurrentTexture() { borrows++; return {
    format: "bgra8unorm", width: 64, height: 64, sampleCount: 1, usage: 16,
    createView: () => ({canvas: true}),
  }; }};
  const colors = [{id: 10}, {id: 0, kind: 1}];
  await f.host.executePacket(packet([pipeline({depth: false}), pass({depth: false, colors}),
    pass({depth: false, colors})]), context);
  assert.equal(borrows, 1); assert.equal(f.passes.length, 2);
  assert.deepEqual(f.passes[0].colorAttachments.map(value => value.view), [{id: 10}, {canvas: true}]);
});

test("MRT matches the actual configured canvas format even when it differs from the preferred format", async () => {
  const f = fixture();
  f.host.capabilityRecord = {preferredCanvasFormat: "bgra8unorm"};
  const context = {getCurrentTexture() { return {
    format: "rgba8unorm", width: 64, height: 64, sampleCount: 1, usage: 16,
    createView: () => ({canvas: true}),
  }; }};
  await f.host.executePacket(packet([pipeline({depth: false, colors: [[2, 15], [2, 9]]}),
    pass({depth: false, colors: [{id: 10}, {id: 0, kind: 1}]})]), context);
  assert.equal(f.passes.length, 1);
});

test("MRT validates native canvas dimensions and physical aliases", async () => {
  for (const alias of [false, true]) {
    const f = fixture();
    const canvas = alias ? f.host.textures.get(10) : {
      format: "bgra8unorm", width: 32, height: 64, sampleCount: 1, usage: 16, createView: () => ({canvas: true}),
    };
    await assert.rejects(f.host.executePacket(packet([pipeline({depth: false}),
      pass({depth: false, colors: [{id: 10}, {id: 0, kind: 1}]})]), {getCurrentTexture: () => canvas}),
    alias ? /must not alias/ : /dimensions/);
  }
});

test("MRT publishes write receipts for all colors, resolves and depth, and full clears recover failed writers", async () => {
  const f = fixture({sampleCount: 4});
  let complete;
  f.validationResults.push(new Promise(resolve => { complete = resolve; }));
  const colors = [{id: 10, resolve: 11}, {id: 20, resolve: 21}];
  const outcome = work => work.then(() => null, error => error);
  const producer = outcome(f.host.executePacket(packet([pass({vertices: 0, colors})])));
  for (const id of [10, 11, 20, 21, 99]) assert.ok(f.host.pendingWrites.has(f.host.textures.get(id)), "missing writer receipt for " + id);
  const consumer = outcome(f.host.executePacket(packet([pass({vertices: 0, depthLoad: 1,
    colors: colors.map(color => ({...color, load: 1}))})])));
  complete({message: "MRT producer rejected"});
  assert.match((await producer).message, /MRT producer rejected/);
  assert.match((await consumer).message, /MRT producer rejected/);
  await f.host.executePacket(packet([pass({vertices: 0, colors})]));
});

const failures = [
  ["zero colors", () => [pipeline({colors: []})], /color count/],
  ["too many colors", () => [pipeline({colors: Array(5).fill([2, 15])})], /color count/],
  ["truncated pipeline colors", () => { const value = pipeline(); value[1].pop(); return [value]; }, /Truncated/],
  ["truncated pass colors", () => { const value = pass(); value[1].pop(); return [value]; }, /Truncated/],
  ["truncated bundle colors", () => { const value = bundle(); value[1].pop(); return [value]; }, /Truncated/],
  ["invalid format", () => [pipeline({colors: [[2, 15], [4, 15]]})], /formatCode/],
  ["invalid mask", () => [pipeline({colors: [[2, 16], [1, 15]]})], /write mask/],
  ["different format order", () => [pipeline({colors: [[1, 15], [2, 15]]}), pass()], /attachment layout/],
  ["different sample count", () => [pipeline({sampleCount: 4}), pass()], /sample count/],
  ["missing depth state", () => [pipeline({depth: false}), pass()], /attachment layout/],
  ["read-only depth write", () => [pass({readOnly: true, depthLoad: 1})], /read-only/],
  ["different bundle layout", () => [bundle({colors: [1, 2]})], /color layout/],
  ["unopened MRT bundle pass", () => [bundle(), executeBundles, pass()], /explicit RenderPassMrt opener/],
  ["draw parameters cross a pass", () => [pass({vertices: 0}), [11, [1, 0, 0]], pass()], /pass boundary/],
  ["aliased attachments", () => [pass({colors: [{id: 10}, {id: 10}]})], /must not alias/],
  ["single-sample resolve", () => [pass({colors: [{id: 10, resolve: 11}, {id: 20}]})], /4x source/],
  ["different extents", f => { f.host.textures.get(20).width = 32; return [pass()]; }, /dimensions/],
  ["missing render usage", f => { f.host.textures.get(20).usage = 4; return [pass()]; }, /format or usage/],
];
for (const [name, commands, expected] of failures) test("MRT rejects " + name + " before submission", async () => {
  const f = fixture(); await f.host.executePacket(packet([pipeline()]));
  const submits = f.events.filter(event => event[0] === "submit").length;
  await assert.rejects(f.host.executePacket(packet(commands(f))), expected);
  assert.equal(f.events.filter(event => event[0] === "submit").length, submits);
  assert.deepEqual(f.scopes, []);
});

