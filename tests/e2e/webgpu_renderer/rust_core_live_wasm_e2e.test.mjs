import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {buildApplication} from '../../../tools/ingest/build_application.mjs';
import {launchChromeWebGpuSession} from './chrome_gpu_verify.mjs';

const REPO_ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../..');
const DEFAULT_WASM_PKG = process.env.F3D_TEST_RUNTIME_PACKAGE ?? path.join(REPO_ROOT, 'out', 'browser-probe');

function serveDirectoryWithCors(rootDir) {
  const mime = {
    '.js': 'application/javascript; charset=utf-8',
    '.mjs': 'application/javascript; charset=utf-8',
    '.wasm': 'application/wasm',
    '.html': 'text/html; charset=utf-8',
    '.json': 'application/json; charset=utf-8',
  };
  const server = http.createServer((req, res) => {
    const cleanPath = decodeURIComponent((req.url || '/').split('?')[0]).replace(/^\/+/, '');
    const full = path.resolve(rootDir, cleanPath);
    if (!full.startsWith(path.resolve(rootDir))) {
      res.writeHead(403); res.end('forbidden'); return;
    }
    if (!fs.existsSync(full) || !fs.statSync(full).isFile()) {
      res.writeHead(404); res.end('not found'); return;
    }
    const ext = path.extname(full);
    res.writeHead(200, {
      'content-type': mime[ext] || 'application/octet-stream',
      'access-control-allow-origin': '*',
      'cache-control': 'no-store',
    });
    fs.createReadStream(full).pipe(res);
  });
  return new Promise(resolve => {
    server.listen(0, '127.0.0.1', () => {
      const {port} = server.address();
      resolve({
        baseUrl: `http://127.0.0.1:${port}`,
        close: () => {
          server.closeAllConnections?.();
          return new Promise(r => server.close(() => r()));
        },
      });
    });
  });
}

test('LIVE compiled f3d_runtime_bg.wasm executes f3d-scene + f3d-gpu 3-frame staging ring & Red-A/Blue-B inside Chrome on real Apple Metal-3 GPU', async () => {
  const wasmBin = path.join(DEFAULT_WASM_PKG, 'f3d_runtime_bg.wasm');
  const wasmJs = path.join(DEFAULT_WASM_PKG, 'f3d_runtime.js');
  assert.ok(
    fs.existsSync(wasmBin) && fs.existsSync(wasmJs),
    `Built Wasm package required at ${DEFAULT_WASM_PKG} (run wasm32 build + wasm-bindgen)`,
  );

  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-live-wasm-e2e-'));
  const entry = path.join(tmp, 'app.mjs');
  fs.writeFileSync(entry, 'export const liveApp = true;\n', 'utf8');
  const outDir = path.join(tmp, 'built');

  const built = await buildApplication(entry, outDir, {
    specializeRustCore: true,
    rustWasmPkgDir: DEFAULT_WASM_PKG,
    requireRustWasm: true,
  });
  assert.equal(built.rustCore.enabled, true);
  assert.equal(built.rustCore.wasmBundled, true);
  assert.equal(built.rustCore.runtimeIntegrated, false);
  assert.equal(built.rustCore.singleWasmInstance, false);
  assert.equal(built.rustCore.implementationOwner, 'packaged-wasm-not-executed');
  assert.ok(built.rustCore.wasmBytes > 10_000, `expected real compiled wasm binary, got ${built.rustCore.wasmBytes} bytes`);

  const pkgServer = await serveDirectoryWithCors(outDir);
  const session = await launchChromeWebGpuSession();
  try {
    const gpuRes = await session.runGpuScript(
      `async ({ device }, p) => {
        const wasmMod = await import(p.baseUrl + '/f3d_wasm/f3d_runtime.js');
        const wasmInstance = await wasmMod.default();
        const { createRustCoreWebGpuBridge } = await import(p.baseUrl + '/f3d_rust_core_bridge.mjs');

        // Confirm real WebAssembly.Memory from the single Wasm instance
        const hasRealWasmMemory = wasmInstance?.memory instanceof WebAssembly.Memory;
        const wasmMemoryBytes = hasRealWasmMemory ? wasmInstance.memory.buffer.byteLength : 0;

        const bridge = createRustCoreWebGpuBridge({
          wasm: wasmMod,
          device,
          nodeCapacity: 32,
          stagingSlotBytes: 8192,
        });

        // Build 3-node scene graph inside compiled Rust f3d-scene::SceneState
        let reads = 0;
        const position = [0, 0, 0];
        Object.defineProperty(position, 0, {get: () => 10 * ++reads});
        const root = bridge.addNode(-1, position, [0, 0, 0, 1], [1, 1, 1], 1.0);
        const child = bridge.addNode(root, [0, 5, -2], [0, 0, 0, 1], [1, 1, 1], 0.5);
        const untouched = bridge.addNode(-1, [-4, 0, 0], [0, 0, 0, 1], [1, 1, 1], 1.0);

        // Frame 1: all 3 nodes dirty -> ONE bulk writeBuffer (144 bytes) into staging slot 0
        bridge.beginFrame();
        const f1Upload = bridge.flushDirtyTransformsToStaging();

        // Read back the actual GPU staging buffer written from Rust AffineRows to verify (10, 5, -2) on child!
        const readXform1 = device.createBuffer({ size: 144, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });

        // Red-A / Blue-B Counterexample via real Rust f3d-gpu::StagingRing disjoint slices in ONE submit!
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

        const enc1 = device.createCommandEncoder();
        enc1.copyBufferToBuffer(f1Upload.buffer, f1Upload.offset, readXform1, 0, 144);
        let rp = enc1.beginRenderPass({ colorAttachments: [{ view: texA.createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }] });
        rp.setPipeline(pipe); rp.setBindGroup(0, bgRed); rp.draw(3); rp.end();
        rp = enc1.beginRenderPass({ colorAttachments: [{ view: texB.createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }] });
        rp.setPipeline(pipe); rp.setBindGroup(0, bgBlue); rp.draw(3); rp.end();
        enc1.copyTextureToBuffer({ texture: texA }, { buffer: readA, bytesPerRow: 256 }, [4, 4, 1]);
        enc1.copyTextureToBuffer({ texture: texB }, { buffer: readB, bytesPerRow: 256 }, [4, 4, 1]);
        device.queue.submit([enc1.finish()]);

        const f1Done = bridge.finishFrame();

        // Frame 2: mutate ONLY root -> Rust dirty-root bitset packs ONLY [root, child] (96 bytes), skipping untouched!
        bridge.beginFrame();
        bridge.setTrs(root, position, [0, 0, 0, 1], [1, 1, 1]);
        const f2Upload = bridge.flushDirtyTransformsToStaging();
        const readXform2 = device.createBuffer({ size: 96, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const enc2 = device.createCommandEncoder();
        enc2.copyBufferToBuffer(f2Upload.buffer, f2Upload.offset, readXform2, 0, 96);
        device.queue.submit([enc2.finish()]);
        const f2Done = bridge.finishFrame();

        await Promise.all([
          f1Done.completionPromise,
          f2Done.completionPromise,
          readXform1.mapAsync(GPUMapMode.READ),
          readXform2.mapAsync(GPUMapMode.READ),
          readA.mapAsync(GPUMapMode.READ),
          readB.mapAsync(GPUMapMode.READ),
        ]);
        const xf1 = Array.from(new Float32Array(readXform1.getMappedRange()));
        const xf2 = Array.from(new Float32Array(readXform2.getMappedRange()));
        const pxA = Array.from(new Uint8Array(readA.getMappedRange()).slice(0, 4));
        const pxB = Array.from(new Uint8Array(readB.getMappedRange()).slice(0, 4));
        readXform1.unmap(); readXform2.unmap(); readA.unmap(); readB.unmap();

        const telemetry = bridge.getTelemetry();
        bridge.dispose();
        for (const r of [readXform1, readXform2, texA, texB, readA, readB]) r.destroy();

        return {
          hasRealWasmMemory,
          wasmMemoryBytes,
          reads,
          f1Dirty: f1Upload.dirtyCount,
          f1Bytes: f1Upload.byteLength,
          f1Slots: f1Upload.dirtySlots,
          f1ChildTxTyTz: [xf1[12 + 3], xf1[12 + 7], xf1[12 + 11]],
          f2Dirty: f2Upload.dirtyCount,
          f2Bytes: f2Upload.byteLength,
          f2Slots: f2Upload.dirtySlots,
          f2ChildTxTyTz: [xf2[12 + 3], xf2[12 + 7], xf2[12 + 11]],
          redOffset: redSlice.offset,
          blueOffset: blueSlice.offset,
          pxA,
          pxB,
          telemetry,
        };
      }`,
      {baseUrl: pkgServer.baseUrl},
    );

    assert.equal(gpuRes.ok, true, JSON.stringify(gpuRes));
    const r = gpuRes.result;
    assert.equal(r.hasRealWasmMemory, true, 'must instantiate real WebAssembly.Memory');
    assert.ok(r.wasmMemoryBytes >= 65536);
    assert.equal(r.reads, 2);

    // Frame 1: 3 dirty nodes packed into 144 bytes with child world translation (10, 5, -2)
    assert.equal(r.f1Dirty, 3);
    assert.equal(r.f1Bytes, 144);
    assert.deepEqual(r.f1Slots, [0, 1, 2]);
    assert.deepEqual(r.f1ChildTxTyTz, [10, 5, -2]);

    // Frame 2: only root + child repacked (96 bytes; untouched node skipped!), child world translation = (20, 5, -2)
    assert.equal(r.f2Dirty, 2);
    assert.equal(r.f2Bytes, 96);
    assert.deepEqual(r.f2Slots, [0, 1]);
    assert.deepEqual(r.f2ChildTxTyTz, [20, 5, -2]);

    // Red-A / Blue-B proof on real Apple Metal-3 GPU via Rust f3d-gpu::StagingRing
    assert.ok(r.blueOffset >= r.redOffset + 256);
    assert.deepEqual(r.pxA, [255, 0, 0, 255]);
    assert.deepEqual(r.pxB, [0, 0, 255, 255]);

    // Honest specialized-webgpu telemetry & clean staging ring retirement
    assert.equal(r.telemetry.route, 'specialized-webgpu');
    assert.equal(r.telemetry.implementationOwner, 'rust-wasm-f3d-runtime');
    assert.equal(r.telemetry.singleWasmInstance, true);
    assert.ok(r.telemetry.wasmCoreCalls >= 10, `expected >=10 real wasmCoreCalls, got ${r.telemetry.wasmCoreCalls}`);
    assert.equal(r.telemetry.inFlightRingSlots, 0);
  } finally {
    await session.close();
    await pkgServer.close();
  }
});
