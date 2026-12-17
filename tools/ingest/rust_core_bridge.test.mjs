import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {buildApplication} from './build_application.mjs';
import {createRustCoreWebGpuBridge} from './rust_core_bridge.mjs';
import {launchChromeWebGpuSession} from '../../tests/e2e/webgpu_renderer/chrome_gpu_verify.mjs';

test('buildApplication --specialize-rust-core packages CPU-only apps without claiming runtime ownership and enforces requireRustWasm', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-rust-core-build-'));
  const entry = path.join(tmp, 'app.mjs');
  fs.writeFileSync(entry, 'export const answer = 42;\n', 'utf8');

  // A packaged dependency is not an executed Rust renderer component.
  const fakePkg = path.join(tmp, 'wasm_pkg');
  fs.mkdirSync(fakePkg);
  fs.writeFileSync(path.join(fakePkg, 'f3d_runtime.js'), 'export default async function init() {}\n', 'utf8');
  fs.writeFileSync(path.join(fakePkg, 'f3d_runtime_bg.wasm'), Buffer.from([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00]));

  const out1 = path.join(tmp, 'out_with_wasm');
  const res1 = await buildApplication(entry, out1, {
    specializeRustCore: true,
    rustWasmPkgDir: fakePkg,
    requireRustWasm: true,
  });
  assert.equal(res1.rustCore.enabled, true);
  assert.equal(res1.rustCore.wasmBundled, true);
  assert.equal(res1.rustCore.runtimeIntegrated, false);
  assert.equal(res1.rustCore.singleWasmInstance, false);
  assert.equal(res1.rustCore.implementationOwner, 'packaged-wasm-not-executed');
  assert.equal(res1.rustCore.wasmBytes, 8);
  assert.ok(res1.emittedFiles.includes('f3d_rust_core_bridge.mjs'));
  assert.ok(res1.emittedFiles.includes('f3d_wasm/f3d_runtime.js'));
  assert.ok(res1.emittedFiles.includes('f3d_wasm/f3d_runtime_bg.wasm'));

  // Missing Wasm package must fail clearly when requireRustWasm=true
  const out2 = path.join(tmp, 'out_missing_strict');
  await assert.rejects(
    () =>
      buildApplication(entry, out2, {
        specializeRustCore: true,
        rustWasmPkgDir: path.join(tmp, 'nonexistent_pkg'),
        requireRustWasm: true,
      }),
    /RUST_CORE_WASM_MISSING/,
  );

  // Missing Wasm package without strict mode honestly marks wasmBundled=false (never fakes Rust ownership!)
  const out3 = path.join(tmp, 'out_missing_honest');
  const res3 = await buildApplication(entry, out3, {
    specializeRustCore: true,
    rustWasmPkgDir: path.join(tmp, 'nonexistent_pkg'),
  });
  assert.equal(res3.rustCore.wasmBundled, false);
  assert.equal(res3.rustCore.implementationOwner, 'host-bridge-awaiting-wasm');
});

test('RustCoreWebGpuBridge enforces 3-frame staging ring & passes Red-A/Blue-B counterexample in ONE submit on real Apple Metal-3 GPU', async () => {
  const session = await launchChromeWebGpuSession();
  try {
    const bridgeCode = fs.readFileSync(new URL('./rust_core_bridge.mjs', import.meta.url), 'utf8');
    // Strip ES `export` keywords so we can evaluate inside Chrome page context alongside a real GPUDevice
    const inlineBridge = bridgeCode.replace(/^export\s+/gm, '');

    const gpuRes = await session.runGpuScript(
      `async ({ device }, p) => {
        ${inlineBridge}

        // ABI-exact test harness for WasmSceneCoreBridge contract (live compiled f3d_runtime_bg.wasm
        // is verified separately whenever out/browser-probe/f3d_runtime_bg.wasm is built).
        class ContractSceneCoreBridge {
          constructor(cap, slotBytes) {
            this.slotBytes = slotBytes;
            this.slots = [0, 0, 0];
            this.inflight = [null, null, null];
            this.activeSlot = -1;
            this.activeEpoch = 0;
            this.nodes = [];
            this.dirty = new Set();
            this.lastDirty = [];
            this.lastMeta = [0, 0, 0, 0];
            this.calls = 0;
            this.bytes = 0;
            this.nextCursor = 0;
          }
          add_node(parent, tx, ty, tz, rx, ry, rz, rw, sx, sy, sz) {
            this.calls++;
            const id = this.nodes.length;
            this.nodes.push({ parent, tx, ty, tz });
            this.dirty.add(id);
            return id;
          }
          set_trs(id, tx, ty, tz) {
            this.calls++;
            this.nodes[id].tx = tx; this.nodes[id].ty = ty; this.nodes[id].tz = tz;
            this.dirty.add(id);
          }
          begin_frame(epoch) {
            this.calls++;
            for (let k = 0; k < 3; k++) {
              const s = (this.nextCursor + k) % 3;
              if (this.inflight[s] === null) {
                this.slots[s] = 0;
                this.activeSlot = s;
                this.activeEpoch = epoch;
                this.nextCursor = (s + 1) % 3;
                return s;
              }
            }
            throw new Error('RingFull');
          }
          _alloc(len) {
            const off = (this.slots[this.activeSlot] + 255) & ~255;
            const alen = (len + 3) & ~3;
            if (off + alen > this.slotBytes) throw new Error('FrameArenaExhausted');
            this.slots[this.activeSlot] = off + alen;
            this.bytes += alen;
            return [this.activeSlot, off, alen];
          }
          propagate_and_pack_staging() {
            this.calls++;
            const list = Array.from(this.dirty);
            this.lastDirty = list;
            this.dirty.clear();
            if (list.length === 0) { this.lastMeta = [this.activeSlot, 0, 0, 0]; return new Uint8Array(0); }
            const bytes = new Uint8Array(list.length * 48);
            const f32 = new Float32Array(bytes.buffer);
            for (let i = 0; i < list.length; i++) {
              const n = this.nodes[list[i]];
              const o = i * 12;
              f32[o] = 1; f32[o + 3] = n.tx;
              f32[o + 5] = 1; f32[o + 7] = n.ty;
              f32[o + 10] = 1; f32[o + 11] = n.tz;
            }
            const [slot, off, alen] = this._alloc(bytes.byteLength);
            this.lastMeta = [slot, off, alen, list.length];
            return bytes;
          }
          acknowledge_staging_upload(epoch, offset) {
            if (epoch !== this.activeEpoch || offset !== this.lastMeta[1]) throw new Error('stale upload');
          }
          invalidate_scene_uploads() { this.nodes.forEach((_, id) => this.dirty.add(id)); }
          stage_uniform_slice(len) {
            this.calls++;
            return this._alloc(len);
          }
          finish_frame() {
            this.calls++;
            const s = this.activeSlot;
            const used = this.slots[s];
            this.inflight[s] = this.activeEpoch;
            this.activeSlot = -1;
            return [s, used];
          }
          retire_completed_epoch(ep) {
            this.calls++;
            let c = 0;
            for (let s = 0; s < 3; s++) {
              if (this.inflight[s] !== null && this.inflight[s] <= ep) {
                this.inflight[s] = null; this.slots[s] = 0; c++;
              }
            }
            return c;
          }
          last_dirty_slots() { return new Uint32Array(this.lastDirty); }
          last_staging_meta() { return new Uint32Array(this.lastMeta); }
          stats_words() {
            const inf = this.inflight.filter(x => x !== null).length;
            return new Uint32Array([this.nodes.length, this.lastDirty.length, inf, this.calls, this.bytes, 3]);
          }
          free() {}
        }

        const bridge = createRustCoreWebGpuBridge({
          wasm: { WasmSceneCoreBridge: ContractSceneCoreBridge },
          device,
          nodeCapacity: 16,
          stagingSlotBytes: 4096,
        });

        // 1. Add 3 scene nodes and flush all 3 in ONE bulk staging write
        const n0 = bridge.addNode(-1, [1, 2, 3], [0, 0, 0, 1], [1, 1, 1], 1);
        const n1 = bridge.addNode(n0, [4, 5, 6], [0, 0, 0, 1], [1, 1, 1], 1);
        const n2 = bridge.addNode(-1, [-1, 0, 2], [0, 0, 0, 1], [1, 1, 1], 1);

        const frame = bridge.beginFrame();
        const xformUpload = bridge.flushDirtyTransformsToStaging();

        // 1b. Non-4-byte-aligned uniform upload (10 bytes) must be padded cleanly for WebGPU writeBuffer!
        const oddSlice = bridge.stageUniformBytes(new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]), 1);

        // 2. Red-A / Blue-B Counterexample in ONE GPU submit:
        //    Stage RED uniform -> stage BLUE uniform (disjoint 256B offset!) -> encode BOTH passes -> ONE submit!
        const redSlice = bridge.stageUniformBytes(new Float32Array([1.0, 0.0, 0.0, 1.0]), 1);
        const blueSlice = bridge.stageUniformBytes(new Float32Array([0.0, 0.0, 1.0, 1.0]), 2);

        const shader = device.createShaderModule({ code: \`
          @group(0) @binding(0) var<uniform> color: vec4<f32>;
          @vertex fn vs(@builtin(vertex_index) idx: u32) -> @builtin(position) vec4<f32> {
            var pos = array<vec2<f32>, 3>(vec2<f32>(-1.0, -1.0), vec2<f32>(3.0, -1.0), vec2<f32>(-1.0, 3.0));
            return vec4<f32>(pos[idx], 0.0, 1.0);
          }
          @fragment fn fs() -> @location(0) vec4<f32> { return color; }
        \` });
        const pipe = await device.createRenderPipelineAsync({
          layout: 'auto',
          vertex: { module: shader, entryPoint: 'vs' },
          fragment: { module: shader, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
        });
        const bgRed = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [{ binding: 0, resource: { buffer: redSlice.buffer, offset: redSlice.offset, size: 16 } }],
        });
        const bgBlue = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [{ binding: 0, resource: { buffer: blueSlice.buffer, offset: blueSlice.offset, size: 16 } }],
        });

        const texA = device.createTexture({ size: [4, 4, 1], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
        const texB = device.createTexture({ size: [4, 4, 1], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
        const readA = device.createBuffer({ size: 256 * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const readB = device.createBuffer({ size: 256 * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });

        const enc = device.createCommandEncoder();
        let rp = enc.beginRenderPass({ colorAttachments: [{ view: texA.createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }] });
        rp.setPipeline(pipe); rp.setBindGroup(0, bgRed); rp.draw(3); rp.end();
        rp = enc.beginRenderPass({ colorAttachments: [{ view: texB.createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }] });
        rp.setPipeline(pipe); rp.setBindGroup(0, bgBlue); rp.draw(3); rp.end();
        enc.copyTextureToBuffer({ texture: texA }, { buffer: readA, bytesPerRow: 256 }, [4, 4, 1]);
        enc.copyTextureToBuffer({ texture: texB }, { buffer: readB, bytesPerRow: 256 }, [4, 4, 1]);
        device.queue.submit([enc.finish()]);

        const done = bridge.finishFrame();
        await Promise.all([done.completionPromise, readA.mapAsync(GPUMapMode.READ), readB.mapAsync(GPUMapMode.READ)]);
        const pxA = Array.from(new Uint8Array(readA.getMappedRange()).slice(0, 4));
        const pxB = Array.from(new Uint8Array(readB.getMappedRange()).slice(0, 4));
        readA.unmap(); readB.unmap();

        const telemetry = bridge.getTelemetry();
        bridge.dispose();
        for (const r of [texA, texB, readA, readB]) r.destroy();
        return {
          xformDirty: xformUpload.dirtyCount,
          xformBytes: xformUpload.byteLength,
          oddByteLength: oddSlice.byteLength,
          oddAlignedLength: oddSlice.alignedLength,
          redOffset: redSlice.offset,
          blueOffset: blueSlice.offset,
          pxA,
          pxB,
          telemetry,
        };
      }`,
      {},
    );

    assert.equal(gpuRes.ok, true, JSON.stringify(gpuRes));
    const r = gpuRes.result;
    assert.equal(r.xformDirty, 3);
    assert.equal(r.oddByteLength, 10);
    assert.equal(r.oddAlignedLength, 12);
    assert.equal(r.xformBytes, 144);
    assert.ok(r.blueOffset >= r.redOffset + 256, `Red-A (${r.redOffset}) and Blue-B (${r.blueOffset}) must be strictly disjoint!`);
    assert.deepEqual(r.pxA, [255, 0, 0, 255], `Target A must stay RED, got ${r.pxA}`);
    assert.deepEqual(r.pxB, [0, 0, 255, 255], `Target B must be BLUE, got ${r.pxB}`);
    assert.equal(r.telemetry.route, 'specialized-webgpu');
    assert.equal(r.telemetry.implementationOwner, 'rust-wasm-f3d-runtime');
    assert.equal(r.telemetry.singleWasmInstance, true);
    assert.ok(r.telemetry.wasmCoreCalls > 0);
    assert.equal(r.telemetry.inFlightRingSlots, 0, 'epoch must retire cleanly after onSubmittedWorkDone');
  } finally {
    await session.close();
  }
});
