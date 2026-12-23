import assert from "node:assert/strict";
import test from "node:test";
import { setImmediate as nextTurn } from "node:timers/promises";
import { measureBridgeRound, startBridgeWasm } from "./bridge_measurement.js";
import { WebGpuBridgeHost } from "./bridge_runtime.js";
import {
  BATCH_HEIGHT, BATCH_PREFIX_COUNT, BATCH_READBACK_SIZE,
  buildRepeatedFrames, buildSharedRows, createWorkloadARunner, createWorkloadCRunner,
  testWorkloadAMeasurementMode,
} from "./workload_ac_measure.js";
import {
  buildUploadFrames, createWorkloadBRunner, scopedUpload, WORKLOAD_B_MEASURE_WARMUP, WORKLOAD_B_MEASURE_MEASURED,
} from "./workload_b_test.js";

test("bulk runner setup requests only persistent resources before the first frame", async () => {
  // Check JS dispatch independently of the Rust wire-level setup test.
  for (const [factory, name, tail] of [
    [createWorkloadARunner, "workload_a_bulk", 0],
    [createWorkloadARunner, "workload_a_bulk_borrowed", 0],
    [createWorkloadCRunner, "workload_c_bulk_bundle", 4],
  ]) {
    const packets = [];
    const host = {
      bundles: new Map(),
      async executePacket(packet) {
        packets.push(packet);
        if (tail) this.bundles.set(200, {});
      },
    };
    const runner = factory(name, host, {
      f3d_build_affine_rows_batch_init_packet: (...args) => args,
    });
    await runner.init();
    assert.deepEqual(packets, [[4000, 256, 256, tail]], name);
    await assert.rejects(factory(name, host, {}).init(), /batch_init_packet/);
    assert.equal(packets.length, 1);
  }
});

test("the final draw and bundle pose differs from every earlier frame by a visible pixel", () => {
  const frames = buildRepeatedFrames(buildSharedRows());
  const final = frames.at(-1);
  for (const earlier of frames.slice(0, -1)) {
    for (const y of [7, BATCH_PREFIX_COUNT * 12 + 7]) {
      assert.equal(Math.round((final[y] - earlier[y]) * BATCH_HEIGHT / 2), 1);
    }
  }
});

test("neither upload slot can pass final readback with bytes from an earlier frame", () => {
  for (const count of [8, WORKLOAD_B_MEASURE_WARMUP + WORKLOAD_B_MEASURE_MEASURED]) {
    const { frames, expected0, expected1 } = buildUploadFrames(count);
    assert.equal(frames.length, count);
    for (const [slot, expected] of [expected0, expected1].entries()) {
      const last = count - 2 + slot;
      assert.equal(expected.byteLength, 192000);
      assert.deepEqual(new Uint8Array(frames[last].buffer), expected);
      const bits = new DataView(expected.buffer);
      assert.equal(bits.getUint32(4, true), 0x80000000);
      assert.equal(bits.getUint32(8, true), 0x7fc01337);
      for (let i = 0; i < count; i++) {
        if (i !== last) assert.notDeepEqual(new Uint8Array(frames[i].buffer), expected);
      }
    }
  }
});

test("generated storage submissions consume the Wasm packer's output on every frame", async () => {
  const host = { device: {}, withErrorScopes: (_, run) => run() };
  const packed = [], submitted = [];
  const wasm = {
    f3d_pack_affine_rows_storage_bytes(rows) {
      const bytes = new Uint8Array(rows.buffer.slice(0));
      packed.push(bytes);
      return bytes;
    },
  };
  const create = exports => createWorkloadBRunner("workload_b_generated_js", host, exports, async () => ({
    initStaticPackedBuffers4000: () => ({}),
    createStaticPackedUploadRunner4000: () => ({
      submitFrame(bytes, _, slot) { submitted.push({bytes, slot}); },
    }),
  }));
  const runner = create(wasm), {frames} = buildUploadFrames(2);
  await runner.init();
  await runner.submitFrame(frames[0], 611);
  await runner.submitFrame(frames[1], 612);
  assert.equal(packed.length, 2);
  assert.deepEqual(submitted.map(frame => frame.slot), [611, 612]);
  for (const [i, frame] of submitted.entries()) assert.equal(frame.bytes, packed[i]);
  await assert.rejects(create({}).init(), /f3d_pack_affine_rows_storage_bytes/);
});

test("a completed upload still fails on delayed validation, with both scopes popped before yielding", async () => {
  const host = new WebGpuBridgeHost();
  const validation = Promise.withResolvers();
  const scopes = [];
  host.device = {
    pushErrorScope(kind) { scopes.push(kind); },
    popErrorScope() { return scopes.pop() === "validation" ? validation.promise : Promise.resolve(null); },
  };
  const submit = scopedUpload(host, () => {
    assert.deepEqual(scopes, ["validation", "out-of-memory"]);
    return Promise.resolve();
  });
  const completion = submit(new Float32Array(12), 611);
  assert.deepEqual(scopes, []);
  await nextTurn();
  validation.resolve({ message: "discarded copy" });
  await assert.rejects(completion, /discarded copy/);
});

test("drain both warmup credits before timing and both measured credits before readback", async () => {
  let clock = 0;
  const fences = [];
  const run = measureBridgeRound(2, 3, (frame) => {
    assert.equal(frame, fences.length);
    const fence = Promise.withResolvers();
    fences.push(fence);
    clock += 1;
    return fence.promise;
  }, () => clock);

  assert.equal(fences.length, 2);
  fences[0].resolve();
  await nextTurn();
  assert.equal(fences.length, 2);
  clock = 100;
  fences[1].resolve();
  await nextTurn();
  assert.equal(fences.length, 4);
  // Completions can settle out of submission order.
  fences[3].resolve();
  await nextTurn();
  assert.equal(fences.length, 4);
  clock = 110;
  fences[2].resolve();
  await nextTurn();
  assert.equal(fences.length, 5);
  clock = 125;
  fences[4].resolve();
  const result = await run;
  assert.equal(result.elapsed_ms, 25);
  assert.equal(result.measured_count, 3);
  assert.equal(result.cpu_duration_ms, 3);
  assert.equal(result.throughput_fps, 120);
  assert.deepEqual(result.per_frame.map(row => [row.frame, row.gpu_elapsed_ms]),
    [[0, 10], [1, 1], [2, 15]]);
});

test("a failed warmup drains the other submission and starts no measured frames", async () => {
  const submitted = [];
  const pending = Promise.withResolvers();
  const run = measureBridgeRound(2, 3, (frame) => {
    submitted.push(frame);
    return frame === 0 ? pending.promise : Promise.reject(new Error("device lost"));
  });
  const rejected = assert.rejects(run, /device lost/);
  await nextTurn();
  pending.resolve();
  await rejected;
  assert.deepEqual(submitted, [0, 1]);
});

test("the initializer receives a compiled module once and returns that instance's memory", async () => {
  // Minimal Wasm module exporting one page of memory.
  const url = new URL("data:application/wasm;base64,AGFzbQEAAAAFAwEAAQcKAQZtZW1vcnkCAA==");
  let instance;
  const { runtime, startup } = await startBridgeWasm(async ({ module_or_path }) => {
    assert.equal(instance, undefined);
    assert.ok(module_or_path instanceof WebAssembly.Module);
    instance = await WebAssembly.instantiate(module_or_path);
    return instance.exports;
  }, url);
  assert.equal(runtime.memory, instance.exports.memory);
  assert.equal(runtime.memory.buffer.byteLength, 65536);
  assert.ok(Number.isFinite(startup.wasm_instantiate_ms));
  assert.ok(Number.isFinite(startup.wasm_fetch_compile_ms));
});

test("successful measured rounds cannot mask failed counting or partial initialization", async () => {
  // Exercise the report logic through its runner seam, without a GPU.
  const pixels = new Uint8Array(BATCH_READBACK_SIZE);
  pixels[0] = 1;
  function failOnce(pass) {
    let starts = 0;
    return () => ({
      implementation_owner: "test runner",
      async init() { if (++starts === pass) throw new Error("setup failed"); },
      async submit() {}, async readback() { return pixels; }, async destroy() {},
    });
  }
  const { variants, measurements } = await testWorkloadAMeasurementMode({ device: { queue: {} } }, {}, {
    workload_a_direct: failOnce(0), workload_a_bulk: failOnce(1),
    workload_a_chatty: failOnce(3), workload_a_generated: failOnce(0),
  });
  assert.equal(variants.workload_a_bulk.status, "FAIL");
  assert.equal(variants.workload_a_chatty.status, "FAIL");
  assert.equal(variants.workload_a_direct.status, "PASS");
  assert.equal(variants.workload_a_generated.status, "PASS");
  const partial = measurements.per_variant_summary.workload_a_chatty;
  assert.equal(partial.init_ms_samples.length, 4);
  assert.equal(partial.init_ms_median, null);
  assert.equal(partial.total_measured_frames, 1200);
});

for (const failure of ["lost", "blank"]) test(`a ${failure} direct readback invalidates every matched comparison`, async () => {
  const pixels = new Uint8Array(BATCH_READBACK_SIZE);
  pixels[0] = 1;
  const black = new Uint8Array(BATCH_READBACK_SIZE);
  black[3] = 255;
  function factory(direct = false) {
    let round = 0;
    return () => ({
      implementation_owner: "test runner",
      async init() {}, async submit() {}, async destroy() {},
      async readback() {
        if (round++ !== 2) return pixels;
        if (direct && failure === "lost") throw new Error("mapping lost");
        return failure === "blank" ? black : pixels;
      },
    });
  }
  const { variants, measurements } = await testWorkloadAMeasurementMode({ device: { queue: {} } }, {}, {
    workload_a_direct: factory(true), workload_a_bulk: factory(),
    workload_a_chatty: factory(), workload_a_generated: factory(),
  });
  assert.equal(measurements.rounds.length, 5);
  assert.equal(variants.workload_a_direct.status, "FAIL");
  assert.match(variants.workload_a_direct.error, failure === "lost" ? /mapping lost/ : /non-zero RGB/);
  for (const key of ["workload_a_bulk", "workload_a_chatty", "workload_a_generated"]) {
    assert.equal(variants[key].status, "FAIL", key);
    assert.match(variants[key].error, /direct reference.*round 2/i);
    assert.equal(measurements.per_variant_summary[key].total_measured_frames, 1200);
  }
});
