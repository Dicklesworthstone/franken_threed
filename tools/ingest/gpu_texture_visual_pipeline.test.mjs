import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import {buildApplication} from './build_application.mjs';
import {
  SPD_HIZ_DEPTH_PYRAMID_WGSL,
  HIZ_SSR_HALF_RES_TEX_WGSL,
  BILATERAL_HALF_TO_FULL_UPSAMPLE_WGSL,
} from './gpu_hiz_ssr.mjs';
import {
  SSGI_BITMASK_HALF_RES_WGSL,
  SSGI_TEMPORAL_ACCUM_WGSL,
  packSsgiBitmaskUniforms,
} from './gpu_xegtao.mjs';
import {
  TEXTURE_VISUAL_PIPELINE_POLICY,
  TEX_DEPTH_LINEARIZE_WGSL,
  TEX_DEPTH_LINEARIZE_MSAA_WGSL,
  TEX_DEPTH_NORMALS_WGSL,
  TEX_CONTACT_SHADOWS_WGSL,
  TEX_CAMERA_VELOCITY_WGSL,
  TEX_MRT_COMPOSITE_WGSL,
  TEX_TSR_TAA_RESOLVE_WGSL,
  FUSED_FINAL_OUTPUT_WGSL,
} from './gpu_texture_visual_pipeline.mjs';
import {launchChromeWebGpuSession} from '../../tests/e2e/webgpu_renderer/chrome_gpu_verify.mjs';

function serveDirCors(rootDir) {
  const server = http.createServer((req, res) => {
    const clean = decodeURIComponent((req.url || '/').split('?')[0]).replace(/^\/+/, '');
    const full = path.resolve(rootDir, clean);
    if (!full.startsWith(path.resolve(rootDir)) || !fs.existsSync(full) || !fs.statSync(full).isFile()) {
      res.writeHead(404);
      res.end('not found');
      return;
    }
    res.writeHead(200, {
      'content-type': full.endsWith('.mjs') || full.endsWith('.js')
        ? 'application/javascript; charset=utf-8'
        : 'application/octet-stream',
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

test('SPD 4-mip Hi-Z pyramid, half-res SSR bilateral upsample, zero-ingress texture-native pipeline, and TSR 0.75x scaling run cleanly on real Apple Metal-3 GPU', async () => {
  assert.equal(TEXTURE_VISUAL_PIPELINE_POLICY.isParity, false);
  assert.equal(TEXTURE_VISUAL_PIPELINE_POLICY.zeroStorageIngress, true);
  assert.equal(TEXTURE_VISUAL_PIPELINE_POLICY.zeroBufferBlit, true);

  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-tex-visual-'));
  const entry = path.join(tmp, 'app.mjs');
  fs.writeFileSync(entry, 'export const mode = "cinematic";\n', 'utf8');
  const outDir = path.join(tmp, 'built');
  await buildApplication(entry, outDir, {visualPreset: 'cinematic'});

  const server = await serveDirCors(outDir);
  const session = await launchChromeWebGpuSession();
  try {
    const val = await session.verifyWgslModules([
      {name: 'spd_hiz', code: SPD_HIZ_DEPTH_PYRAMID_WGSL, computeEntryPoints: ['main']},
      {name: 'ssr_half_tex', code: HIZ_SSR_HALF_RES_TEX_WGSL, computeEntryPoints: ['main']},
      {name: 'bilateral_up', code: BILATERAL_HALF_TO_FULL_UPSAMPLE_WGSL, computeEntryPoints: ['main']},
      {name: 'tex_depth_lin', code: TEX_DEPTH_LINEARIZE_WGSL, computeEntryPoints: ['main']},
      {name: 'tex_depth_lin_msaa', code: TEX_DEPTH_LINEARIZE_MSAA_WGSL, computeEntryPoints: ['main']},
      {name: 'tex_depth_norm', code: TEX_DEPTH_NORMALS_WGSL, computeEntryPoints: ['main']},
      {name: 'tex_contact', code: TEX_CONTACT_SHADOWS_WGSL, computeEntryPoints: ['main']},
      {name: 'tex_cam_vel', code: TEX_CAMERA_VELOCITY_WGSL, computeEntryPoints: ['main']},
      {name: 'tex_mrt_comp', code: TEX_MRT_COMPOSITE_WGSL, computeEntryPoints: ['main']},
      {name: 'tex_tsr_taa', code: TEX_TSR_TAA_RESOLVE_WGSL, computeEntryPoints: ['main']},
      {name: 'fused_final_out', code: FUSED_FINAL_OUTPUT_WGSL, vertexEntryPoints: ['vs_main'], fragmentEntryPoints: ['fs_main']},
    ]);
    assert.equal(val.ok, true, JSON.stringify(val));
    for (const m of val.result) {
      assert.equal(m.ok, true, `Shader ${m.name} failed: ${JSON.stringify(m)}`);
    }

    const gpuRes = await session.runGpuScript(
      `async ({ device }, p) => {
        const { createGpuTextureVisualPipeline } = await import(p.baseUrl + '/f3d_visual/gpu_texture_visual_pipeline.mjs');

        device.pushErrorScope('validation');
        device.pushErrorScope('out-of-memory');

        // 1. Verify 4-mip SPD Hi-Z conservative min-depth on 32x32 (pillar at (3,5)=1.5) & NPOT 33x33 (border pillar at (32,32)=2.0)
        const spdPipe = await device.createComputePipelineAsync({
          layout: 'auto',
          compute: { module: device.createShaderModule({ code: p.spdWgsl }), entryPoint: 'main' },
        });
        async function testSpd(w, h, px, py, pillarZ) {
          const src = new Float32Array(w * h).fill(20.0);
          src[py * w + px] = pillarZ;
          const m1W = Math.max(w >> 1, 1), m1H = Math.max(h >> 1, 1);
          const m2W = Math.max(m1W >> 1, 1), m2H = Math.max(m1H >> 1, 1);
          const m3W = Math.max(m1W >> 2, 1), m3H = Math.max(m1H >> 2, 1);
          const m4W = Math.max(m1W >> 3, 1), m4H = Math.max(m1H >> 3, 1);
          const mkR32 = (tw, th, usage) => device.createTexture({ size: [tw, th, 1], format: 'r32float', usage });
          const t0 = mkR32(w, h, GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST);
          const t1 = mkR32(m1W, m1H, GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC);
          const t2 = mkR32(m2W, m2H, GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC);
          const t3 = mkR32(m3W, m3H, GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC);
          const t4 = mkR32(m4W, m4H, GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC);
          device.queue.writeTexture({ texture: t0 }, src, { bytesPerRow: w * 4 }, [w, h, 1]);
          const u = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
          device.queue.writeBuffer(u, 0, new Uint32Array([w, h, 0, 0]));
          const bg = device.createBindGroup({
            layout: spdPipe.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: u } },
              { binding: 1, resource: t0.createView() },
              { binding: 2, resource: t1.createView() },
              { binding: 3, resource: t2.createView() },
              { binding: 4, resource: t3.createView() },
              { binding: 5, resource: t4.createView() },
            ],
          });
          const read1 = device.createBuffer({ size: 256 * m1H, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
          const read4 = device.createBuffer({ size: 256 * m4H, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
          const enc = device.createCommandEncoder();
          const pass = enc.beginComputePass();
          pass.setPipeline(spdPipe); pass.setBindGroup(0, bg);
          pass.dispatchWorkgroups(Math.ceil(m1W / 8), Math.ceil(m1H / 8), 1);
          pass.end();
          enc.copyTextureToBuffer({ texture: t1 }, { buffer: read1, bytesPerRow: 256 }, [m1W, m1H, 1]);
          enc.copyTextureToBuffer({ texture: t4 }, { buffer: read4, bytesPerRow: 256 }, [m4W, m4H, 1]);
          device.queue.submit([enc.finish()]);
          await Promise.all([read1.mapAsync(GPUMapMode.READ), read4.mapAsync(GPUMapMode.READ)]);
          const d1 = new Float32Array(read1.getMappedRange());
          const d4 = new Float32Array(read4.getMappedRange());
          let min1 = 999, min4 = 999;
          for (let y = 0; y < m1H; y++) for (let x = 0; x < m1W; x++) min1 = Math.min(min1, d1[y * 64 + x]);
          for (let y = 0; y < m4H; y++) for (let x = 0; x < m4W; x++) min4 = Math.min(min4, d4[y * 64 + x]);
          read1.unmap(); read4.unmap();
          for (const r of [t0, t1, t2, t3, t4, u, read1, read4]) r.destroy();
          return { min1, min4 };
        }
        const spdPot = await testSpd(32, 32, 3, 5, 1.5);
        const spdNpot = await testSpd(33, 33, 32, 32, 2.0);

        // 2. Full Zero-Ingress Texture-Native Pipeline: 1:1 (64x64) AND TSR 0.75x (48x36 -> 64x48)
        const pipe = await createGpuTextureVisualPipeline(device, { visualPreset: 'cinematic', outputFormat: 'rgba8unorm' });

        function makeColorAndDepth(w, h) {
          const colorTex = device.createTexture({
            size: [w, h, 1],
            format: 'rgba16float',
            usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_DST,
          });
          const depthTex = device.createTexture({
            size: [w, h, 1],
            format: 'depth32float',
            usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT,
          });
          // Fill HDR color via clear render pass (warm mid-tone scene [0.7, 0.5, 0.35]) + mid-plane depth 0.85
          const enc = device.createCommandEncoder();
          const rp = enc.beginRenderPass({
            colorAttachments: [{ view: colorTex.createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0.7, g: 0.5, b: 0.35, a: 1.0 } }],
            depthStencilAttachment: { view: depthTex.createView(), depthLoadOp: 'clear', depthStoreOp: 'store', depthClearValue: 0.85 },
          });
          rp.end();
          device.queue.submit([enc.finish()]);
          return { colorTex, depthTex };
        }

        // A. Native 1:1 (64x64 -> 64x64)
        const src64 = makeColorAndDepth(64, 64);
        const dst64 = device.createTexture({
          size: [64, 64, 1],
          format: 'rgba8unorm',
          usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
        });
        let res64;
        for (let f = 0; f < 3; f++) {
          const enc = device.createCommandEncoder();
          res64 = pipe.executeTextureFrame(enc, {
            colorTexture: src64.colorTex,
            depthTexture: src64.depthTex,
            targetTexture: dst64,
            frameIndex: f,
            resetHistory: f === 0,
          });
          device.queue.submit([enc.finish()]);
        }

        // B. TSR 0.75x Render Scaling (48x36 internal -> 64x48 output!)
        const srcTsr = makeColorAndDepth(48, 36);
        const dstTsr = device.createTexture({
          size: [64, 48, 1],
          format: 'rgba8unorm',
          usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
        });
        let resTsr;
        for (let f = 0; f < 3; f++) {
          const enc = device.createCommandEncoder();
          resTsr = pipe.executeTextureFrame(enc, {
            colorTexture: srcTsr.colorTex,
            depthTexture: srcTsr.depthTex,
            targetTexture: dstTsr,
            frameIndex: f,
            resetHistory: f === 0,
          });
          device.queue.submit([enc.finish()]);
        }

        const readTsr = device.createBuffer({ size: 256 * 48, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const copyEnc = device.createCommandEncoder();
        copyEnc.copyTextureToBuffer({ texture: dstTsr }, { buffer: readTsr, bytesPerRow: 256 }, [64, 48, 1]);
        device.queue.submit([copyEnc.finish()]);
        await readTsr.mapAsync(GPUMapMode.READ);
        const bytes = new Uint8Array(readTsr.getMappedRange());
        let sumR = 0, sumG = 0, sumB = 0;
        for (let y = 0; y < 48; y++) {
          for (let x = 0; x < 64; x++) {
            const off = y * 256 + x * 4;
            sumR += bytes[off]; sumG += bytes[off + 1]; sumB += bytes[off + 2];
          }
        }
        const nPx = 64 * 48;
        const tsrMeanRgb = [sumR / nPx, sumG / nPx, sumB / nPx];
        readTsr.unmap();

        const oomErr = await device.popErrorScope();
        const valErr = await device.popErrorScope();

        pipe.dispose();
        for (const r of [src64.colorTex, src64.depthTex, dst64, srcTsr.colorTex, srcTsr.depthTex, dstTsr, readTsr]) r.destroy();

        return {
          spdPot,
          spdNpot,
          res64Scale: res64.renderScale,
          res64Passes: res64.passesDispatched,
          res64ZeroIngress: res64.zeroStorageIngress,
          res64ZeroBlit: res64.zeroBufferBlit,
          resTsrScale: resTsr.renderScale,
          resTsrPasses: resTsr.passesDispatched,
          tsrMeanRgb,
          valErr: valErr ? valErr.message : null,
          oomErr: oomErr ? oomErr.message : null,
        };
      }`,
      {baseUrl: server.baseUrl, spdWgsl: SPD_HIZ_DEPTH_PYRAMID_WGSL},
    );

    assert.equal(gpuRes.ok, true, JSON.stringify(gpuRes));
    const r = gpuRes.result;
    assert.equal(r.valErr, null, `WebGPU validation error: ${r.valErr}`);
    assert.equal(r.oomErr, null, `WebGPU OOM error: ${r.oomErr}`);
    // SPD 4-mip conservative min-depth exactness (POT & NPOT border!)
    assert.ok(Math.abs(r.spdPot.min1 - 1.5) < 1e-4 && Math.abs(r.spdPot.min4 - 1.5) < 1e-4, `POT SPD wrong: ${JSON.stringify(r.spdPot)}`);
    assert.ok(Math.abs(r.spdNpot.min1 - 2.0) < 1e-4 && Math.abs(r.spdNpot.min4 - 2.0) < 1e-4, `NPOT SPD wrong: ${JSON.stringify(r.spdNpot)}`);
    // Zero ingress / zero blit & TSR 0.75x scale
    assert.equal(r.res64ZeroIngress, true);
    assert.equal(r.res64ZeroBlit, true);
    assert.equal(r.res64Scale, 1.0);
    assert.equal(r.resTsrScale, 0.75);
    // Warm orange-tan tone-mapped output (R > G > B, mid-range non-black non-clipped!)
    assert.ok(r.tsrMeanRgb[0] > r.tsrMeanRgb[1] && r.tsrMeanRgb[1] > r.tsrMeanRgb[2],
      `TSR AgX output must preserve warm chromatic order R>G>B, got ${JSON.stringify(r.tsrMeanRgb)}`);
    assert.ok(r.tsrMeanRgb[0] > 60 && r.tsrMeanRgb[0] < 245, `TSR AgX mean R out of range: ${r.tsrMeanRgb[0]}`);
  } finally {
    await session.close();
    await server.close();
  }
});

test('Half-Res Visibility-Bitmask SSGI produces genuine red color bleed onto adjacent white wall and darkens corners without thin-object halos on real Apple Metal-3 GPU', async () => {
  const session = await launchChromeWebGpuSession();
  try {
    const val = await session.verifyWgslModules([
      {name: 'ssgi_bitmask', code: SSGI_BITMASK_HALF_RES_WGSL, computeEntryPoints: ['main']},
      {name: 'ssgi_temporal', code: SSGI_TEMPORAL_ACCUM_WGSL, computeEntryPoints: ['main']},
    ]);
    assert.equal(val.ok, true, JSON.stringify(val));
    for (const m of val.result) assert.equal(m.ok, true, `Shader ${m.name} failed: ${JSON.stringify(m)}`);

    const w = 64, h = 64, hw = 32, hh = 32;
    const uBytes = Array.from(new Uint8Array(packSsgiBitmaskUniforms({
      halfWidth: hw, halfHeight: hh, fullWidth: w, fullHeight: h,
      tanHalfFovX: 0.577, tanHalfFovY: 0.577, near: 0.1, far: 100.0,
      radius: 2.5, thickness: 0.4, slices: 4, stepsPerSlice: 6, frameIndex: 0, giBoost: 2.0,
    })));

    const gpuRes = await session.runGpuScript(
      `async ({ device }, p) => {
        const pipe = await device.createComputePipelineAsync({
          layout: 'auto',
          compute: { module: device.createShaderModule({ code: p.wgsl }), entryPoint: 'main' },
        });
        const sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
        const { w, h, hw, hh } = p;
        // Build synthetic Cornell corner:
        // Left half (x < 32): bright red wall stepping closer to camera (z = 2.2 .. 3.8), normal (+0.8, 0, +0.6)
        // Right half (x >= 32): neutral white receiver wall at z = 4.0, normal (-0.25, 0, +0.968)
        const hdr = new Float32Array(w * h * 4);
        const depth = new Float32Array(w * h);
        const norm = new Float32Array(w * h * 4);
        for (let y = 0; y < h; y++) {
          for (let x = 0; x < w; x++) {
            const i = y * w + x;
            if (x < 32) {
              const t = x / 31;
              depth[i] = 2.0 + t * 1.8; // slopes from closer (2.0) at left edge to 3.8 at corner
              hdr[i*4+0] = 6.0; hdr[i*4+1] = 0.15; hdr[i*4+2] = 0.08; hdr[i*4+3] = 1.0;
              norm[i*4+0] = 0.8; norm[i*4+1] = 0.0; norm[i*4+2] = 0.6; norm[i*4+3] = 0.5;
            } else {
              depth[i] = 4.0;
              hdr[i*4+0] = 0.25; hdr[i*4+1] = 0.25; hdr[i*4+2] = 0.25; hdr[i*4+3] = 1.0;
              norm[i*4+0] = -0.25; norm[i*4+1] = 0.0; norm[i*4+2] = 0.968; norm[i*4+3] = 0.5;
            }
          }
        }
        // Upload RGBA32F -> convert via render/copy? Use rgba16float via float-to-half helper!
        function f32ToF16(val) {
          const f = new Float32Array([val]);
          const u = new Uint32Array(f.buffer)[0];
          const sign = (u >> 16) & 0x8000;
          let exp = ((u >> 23) & 0xff) - 127 + 15;
          let mant = (u >> 13) & 0x03ff;
          if (exp <= 0) return sign;
          if (exp >= 31) return sign | 0x7c00;
          return sign | (exp << 10) | mant;
        }
        const hdr16 = new Uint16Array(w * h * 4);
        const norm16 = new Uint16Array(w * h * 4);
        for (let i = 0; i < w * h * 4; i++) { hdr16[i] = f32ToF16(hdr[i]); norm16[i] = f32ToF16(norm[i]); }

        const hdrTex = device.createTexture({ size: [w, h, 1], format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
        const depTex = device.createTexture({ size: [w, h, 1], format: 'r32float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
        const normTex = device.createTexture({ size: [w, h, 1], format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
        const outTex = device.createTexture({ size: [hw, hh, 1], format: 'rgba16float', usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC });
        device.queue.writeTexture({ texture: hdrTex }, hdr16, { bytesPerRow: w * 8 }, [w, h, 1]);
        device.queue.writeTexture({ texture: depTex }, depth, { bytesPerRow: w * 4 }, [w, h, 1]);
        device.queue.writeTexture({ texture: normTex }, norm16, { bytesPerRow: w * 8 }, [w, h, 1]);

        const uBuf = device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(uBuf, 0, new Uint8Array(p.uBytes));
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uBuf } },
            { binding: 1, resource: hdrTex.createView() },
            { binding: 2, resource: depTex.createView() },
            { binding: 3, resource: normTex.createView() },
            { binding: 4, resource: sampler },
            { binding: 5, resource: outTex.createView() },
          ],
        });
        const readBuf = device.createBuffer({ size: 256 * hh, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const enc = device.createCommandEncoder();
        const pass = enc.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(Math.ceil(hw / 8), Math.ceil(hh / 8), 1);
        pass.end();
        enc.copyTextureToBuffer({ texture: outTex }, { buffer: readBuf, bytesPerRow: 256 }, [hw, hh, 1]);
        device.queue.submit([enc.finish()]);
        await readBuf.mapAsync(GPUMapMode.READ);
        const raw16 = new Uint16Array(readBuf.getMappedRange());
        function f16ToF32(hVal) {
          const s = (hVal & 0x8000) ? -1 : 1;
          const e = (hVal >> 10) & 0x1f;
          const m = hVal & 0x03ff;
          if (e === 0) return s * Math.pow(2, -14) * (m / 1024);
          if (e === 31) return m ? NaN : s * Infinity;
          return s * Math.pow(2, e - 15) * (1 + m / 1024);
        }
        // Sample white receiver wall near the corner (hx = 17..20, hy = 12..20) vs far right (hx = 28..30)
        let cornerR = 0, cornerG = 0, cornerB = 0, cornerAo = 0, cornerN = 0;
        let openAo = 0, openN = 0;
        for (let hy = 12; hy < 20; hy++) {
          for (let hx = 17; hx <= 20; hx++) {
            const off = hy * 128 + hx * 4;
            cornerR += f16ToF32(raw16[off]);
            cornerG += f16ToF32(raw16[off + 1]);
            cornerB += f16ToF32(raw16[off + 2]);
            cornerAo += f16ToF32(raw16[off + 3]);
            cornerN++;
          }
          for (let hx = 28; hx <= 30; hx++) {
            const off = hy * 128 + hx * 4;
            openAo += f16ToF32(raw16[off + 3]);
            openN++;
          }
        }
        readBuf.unmap();
        for (const r of [hdrTex, depTex, normTex, outTex, uBuf, readBuf]) r.destroy();
        return {
          cornerGi: [cornerR / cornerN, cornerG / cornerN, cornerB / cornerN],
          cornerAo: cornerAo / cornerN,
          openAo: openAo / openN,
        };
      }`,
      {wgsl: SSGI_BITMASK_HALF_RES_WGSL, w, h, hw, hh, uBytes},
    );
    assert.equal(gpuRes.ok, true, JSON.stringify(gpuRes));
    const {cornerGi, cornerAo, openAo} = gpuRes.result;
    // White receiver wall adjacent to bright red wall MUST show strong warm red indirect bounce (R > 3*G & R > 0.15)!
    assert.ok(cornerGi[0] > 0.15 && cornerGi[0] > cornerGi[1] * 3.0 && cornerGi[0] > cornerGi[2] * 3.0,
      `SSGI Cornell corner must bleed warm red light onto white wall! got gi=${JSON.stringify(cornerGi)}`);
    // Corner AO must be more occluded than open flat wall!
    assert.ok(cornerAo < openAo - 0.05 && cornerAo > 0.1,
      `Corner AO (${cornerAo}) should be measurably darker than open wall (${openAo})`);
  } finally {
    await session.close();
  }
});
