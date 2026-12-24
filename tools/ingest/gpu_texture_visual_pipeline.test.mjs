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
  SSGI_BITMASK_UNIFORM_BYTES,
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
  tsrResolveF32,
  FUSED_FINAL_OUTPUT_WGSL,
  FUSED_OUTPUT_UNIFORM_BYTES,
  packFusedOutputUniforms,
} from './gpu_texture_visual_pipeline.mjs';
import {launchChromeWebGpuSession} from '../../tests/e2e/webgpu_renderer/chrome_gpu_verify.mjs';
import {SVGF_ATROUS_WAVELET_WGSL, SVGF_TEMPORAL_MOMENTS_WGSL} from './gpu_svgf_motion_blur.mjs';
import {TEX_TSR_TAA_RESOLVE_F16_WGSL,tsrResolveF16} from './gpu_vq_f16_governor.mjs';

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
      {name: 'tex_cam_vel', code: TEX_CAMERA_VELOCITY_WGSL, computeEntryPoints: ['main', 'merge']},
      {name: 'tex_mrt_comp', code: TEX_MRT_COMPOSITE_WGSL, computeEntryPoints: ['main']},
      {name: 'tex_tsr_taa', code: TEX_TSR_TAA_RESOLVE_WGSL, computeEntryPoints: ['main']},
      {name: 'fused_final_out', code: FUSED_FINAL_OUTPUT_WGSL, vertexEntryPoints: ['vs_main'], fragmentEntryPoints: ['fs_main']},
    ]);
    assert.equal(val.ok, true, JSON.stringify(val));
    for (const m of val.result) {
      assert.equal(m.ok, true, `Shader ${m.name} failed: ${JSON.stringify(m)}`);
    }

    // A constant HDR field stays constant through each normalized filter.
    // Four red taps overflow half precision if added before weighting.
    if (session.features.includes('shader-f16')) {
      const hdr = await session.runGpuScript(`async ({device}, baseUrl) => {
        const {createGpuAnimationBloom} = await import(baseUrl + '/f3d_visual/animation_bloom.mjs');
        const texture = () => device.createTexture({size: [63, 63], format: 'rgba16float',
          usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC});
        const source = texture(), target = texture(), enc = device.createCommandEncoder();
        enc.beginRenderPass({colorAttachments: [{view: source.createView(), loadOp: 'clear',
          storeOp: 'store', clearValue: [20480, 8192, 1024, 1]}]}).end();
        device.queue.submit([enc.finish()]);
        const values = [];
        for (const levels of [1, 2, 5, 6]) for (const nativeFiltering of [false, true]) {
          const bloom = await createGpuAnimationBloom(device, {mode: 'dual-kawase-karis',
            threshold: 0, strength: 0.5, levels, nativeFiltering});
          bloom.render({source, target});
          const read = device.createBuffer({size: 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ});
          const copy = device.createCommandEncoder();
          copy.copyTextureToBuffer({texture: target}, {buffer: read}, [1, 1]);
          device.queue.submit([copy.finish()]);
          await read.mapAsync(GPUMapMode.READ);
          values.push([bloom.lastRender.levels, bloom.usingShaderF16, bloom.nativeFiltering,
            ...new Float16Array(read.getMappedRange())]);
          read.unmap(); read.destroy(); bloom.dispose();
        }
        source.destroy(); target.destroy();
        return values;
      }`, server.baseUrl, {fresh: true, requiredFeatures: ['shader-f16']});
      assert.equal(hdr.ok, true, JSON.stringify(hdr));
      assert.deepEqual(hdr.result, [1, 2, 5, 6].flatMap(levels =>
        [false, true].map(native => [levels, true, native, 30720, 12288, 1536, 1])));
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
        const contactPipe = await device.createComputePipelineAsync({
          layout: 'auto', compute: {module: device.createShaderModule({code: p.contactWgsl}), entryPoint: 'main'},
        });
        async function testSpd(w, h, px, py, pillarZ, probe = null) {
          const {lamp, owner = null, strip, distance = 14, radius = 0, offset = 1} = probe ?? {};
          const src = new Float32Array(w * h).fill(20.0);
          if (probe?.clutter) src.fill(pillarZ, (py - 1) * w, py * w);
          if (strip?.length === 3) {
            // End the receiver at the probe column. A receding ray would
            // otherwise intersect the receiver itself before the pillar.
            for (let y = 0; y < h; y++) src.fill(100, y * w + px - 13, (y + 1) * w);
          }
          src.fill(pillarZ, py * w + px - radius, py * w + px + radius + 1);
          const m1W = Math.max(w >> 1, 1), m1H = Math.max(h >> 1, 1);
          const m2W = Math.max(m1W >> 1, 1), m2H = Math.max(m1H >> 1, 1);
          const m3W = Math.max(m1W >> 2, 1), m3H = Math.max(m1H >> 2, 1);
          const m4W = Math.max(m1W >> 3, 1), m4H = Math.max(m1H >> 3, 1);
          const mkR32 = (tw, th, usage) => device.createTexture({ size: [tw, th, 1], format: 'r32float', usage: usage | GPUTextureUsage.TEXTURE_BINDING });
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
          const read1 = device.createBuffer({ size: strip ? 512 * h : 256 * m1H, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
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
          let contact;
          if (probe) {
            // The default orthographic case advances one pixel per step
            // with a blocker on the unpaired right edge of an odd viewport.
            const params = new Float32Array(20 + 64 * 4);
            params.set([w, h, 1/w, 1/h, 1.65, 1.65, .1, 100, 1, 0, 0, 1.6]);
            if (lamp) params.set(lamp, 8);
            if (strip) params.set([strip[0], -strip[1], strip[2] ?? 0], 8);
            new Uint32Array(params.buffer)[12] = owner !== null ? 10 : lamp ? 6 : 2;
            if (strip?.length === 3) {
              params[4] = params[5] = 1.65 / 20;
              new Uint32Array(params.buffer)[12] = 0;
            }
            new Uint32Array(params.buffer)[14] = 64;
            params[16] = .08;
            params.set([.95, 0, -20, 1, 1, 0, 0, 0], 20);
            params.set([1.8, 0, -20, 1], 20 + 63 * 4);
            const flags = device.createTexture({size: [w,h], format: 'rg8unorm',
              usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST});
            if (owner !== null) {
              const labels = new Uint8Array(w*h*2);
              for (let i = 0; i < labels.length; i += 2) labels[i] = owner;
              device.queue.writeTexture({texture: flags}, labels, {bytesPerRow: w*2}, [w,h]);
            }
            const uniform = device.createBuffer({size: params.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST});
            device.queue.writeBuffer(uniform, 0, params);
            const out = mkR32(w, h, GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC);
            const group = device.createBindGroup({layout: contactPipe.getBindGroupLayout(0),
              entries: [{binding: 0, resource: {buffer: uniform}}, ...[t0, out, t1, t2, t3, t4, flags]
                .map((tex, i) => ({binding: i + 1, resource: tex.createView()}))]});
            const e = device.createCommandEncoder(), cs = e.beginComputePass();
            cs.setPipeline(contactPipe); cs.setBindGroup(0, group);
            cs.dispatchWorkgroups(Math.ceil(w / 8), Math.ceil(h / 8)); cs.end();
            const origin = strip ? [0, 0] : [px - distance, py];
            e.copyTextureToBuffer({texture: out, origin}, {buffer: read1, bytesPerRow: strip ? 512 : 256}, strip ? [w,h] : [1,offset+1]);
            device.queue.submit([e.finish()]);
            await read1.mapAsync(GPUMapMode.READ);
            const visibility = new Float32Array(read1.getMappedRange());
            contact = [visibility[0], visibility[64]];
            if (offset > 1) contact.push(visibility[offset * 64]);
            if (strip) {
              const [dx, dy] = strip;
              contact = Array.from({length: 48}, (_, i) => {
                const hit = (py - Math.round((i + 1) * dy)) * 128 + px - Math.round((i + 1) * dx);
                return [visibility[hit], visibility[hit + (Math.abs(dx) === 1 ? 128 : 1)]];
              });
            }
            read1.unmap(); uniform.destroy(); out.destroy(); flags.destroy();
          }
          for (const r of [t0, t1, t2, t3, t4, u, read1, read4]) r.destroy();
          return { min1, min4, contact };
        }
        const spdPot = await testSpd(32, 32, 3, 5, 1.5);
        const spdNpot = await testSpd(33, 33, 32, 32, 2.0);
        const {contact} = await testSpd(33, 33, 32, 16, 19.95, {});
        // Receiver (.2, 0, -20), pillar at x=1.6. Only the first lamp
        // reaches through the pillar. The next two stop short or turn away.
        const lamps = [];
        for (const lamp of [[1.8, 0, -20], [.95, 0, -20], [.2, 1.6, -20]])
          lamps.push((await testSpd(33, 33, 32, 16, 19.95, {lamp})).contact[0]);
        const indexed = [];
        for (const owner of [1, 2, 64, 128 + 64, 65, 0, 255])
          indexed.push((await testSpd(33, 33, 32, 16, 19.95, {owner})).contact[0]);

        // The same contact length projects to 48 pixels here. A single
        // texel must occlude every receiver along its strip, across tile
        // boundaries, without spreading onto the adjacent parallel strip.
        const strips = [];
        for (const strip of [[1,0], [-1,0], [0,1], [0,-1], [1,1], [-1,1], [1,-.4], [-.4,1]])
          strips.push((await testSpd(99, 99, 49, 49, 19.95, {strip})).contact);
        // Row 48 poisons every coarse minimum along row 49. Even when
        // the cell budget runs out, the original trace must still reach
        // a three-pixel blocker at distance 39 and leave row 50 clear.
        const clutter = (await testSpd(99, 99, 49, 49, 19.95, {distance: 39, radius: 1, clutter: true})).contact;
        // At 30 pixels per view unit the ray from x=-14/30 reaches
        // x=0 after 14*sqrt(5)/30 units. The ray depth there is 20 ± 28/30.
        const perspective = [];
        for (const dz of [-2, 2]) {
          const z = 20 - dz * 14/30;
          const {contact} = await testSpd(99, 99, 49, 49, z - .04, {strip: [1,0,dz]});
          perspective.push(contact[13]);
        }
        // A three-pixel bar is 24 pixels away. Only the lamp on
        // the far side reaches it. Both rays project longer than 16 pixels.
        // A point light converges at row 49, so the neighboring ray also
        // crosses the bar. Row 53 stays a full pixel clear at the bar.
        const beyond = [];
        for (const x of [-.1, .3])
          beyond.push((await testSpd(99, 99, 49, 49, 19.95, {lamp: [x,0,-20], distance: 24, radius: 1, offset: 4})).contact);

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

        // A third use also exercises wraparound of the two history slots.
        async function renderBatch(combined, pipeline = pipe) {
          const read = device.createBuffer({
            size: 3 * 256 * 64, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
          });
          let enc = device.createCommandEncoder();
          for (let i = 0; i < 3; i++) {
            pipeline.executeTextureFrame(enc, {
              colorTexture: src64.colorTex, depthTexture: src64.depthTex, targetTexture: dst64,
              frameIndex: 8, resetHistory: true, exposure: [0.25, 2, 1][i], near: i ? 1 : 0.1,
              sunDirection: [[0, 1, 0], [1, .1, 0], [0, .3, 1]][i], far: [10, 100, 30][i],
              rcasSharpness: i ? 0.5 : 0, applyDither: false, enableMotionBlur: true,
            });
            enc.copyTextureToBuffer({texture: dst64}, {buffer: read, offset: i * 256 * 64, bytesPerRow: 256}, [64, 64, 1]);
            if (!combined && i < 2) {
              device.queue.submit([enc.finish()]);
              enc = device.createCommandEncoder();
            }
          }
          device.queue.submit([enc.finish()]);
          await read.mapAsync(GPUMapMode.READ);
          const pixels = new Uint8Array(read.getMappedRange()).slice();
          read.unmap();
          read.destroy();
          return pixels;
        }
        const separate = await renderBatch(false), combined = await renderBatch(true);
        const inline = await createGpuTextureVisualPipeline(device, {visualPreset: 'cinematic', sampleCount: 1});
        const inlineBatch = await renderBatch(true, inline);
        inline.dispose();
        const inlineDiffBytes = inlineBatch.reduce((n, byte, i) => n + Number(byte !== separate[i]), 0);
        const distinct = separate[0] < separate[2 * 256 * 64] && separate[2 * 256 * 64] < separate[256 * 64];
        const batchDiffBytes = combined.reduce((n, byte, i) => n + Number(byte !== separate[i]), 0);

        // A large model against an authored background is not a distant landscape.
        // Switch the background on the same pipeline to catch stale aerial state.
        const sky = {paintSkyBackdrop: true, skyBackdropGain: 1};
        const air = [], backdrops = [
          {hasUserBackground: true}, {}, {isCompositedAlpha: true}, {},
          {hasUserBackground: true, deferredIndirect: {continuousLaw: sky}},
          {hasUserBackground: true},
          {hasUserBackground: true, depthTexture: null}, {hasUserBackground: true, depthTexture: null},
          {hasUserBackground: true}, {hasUserFog: true}, {deferredIndirect: {fogFrame: {}}},
          {continuousLaw: {paintSkyBackdrop: false, skyBackdropGain: 0}}, {},
        ];
        const samples = device.createBuffer({size: 256 * backdrops.length,
          usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ});
        for (const backdrop of backdrops) {
          const before = pipe.atmosphereDiagnostics.aerialDispatches;
          const enc = device.createCommandEncoder();
          const result = pipe.executeTextureFrame(enc, {
            colorTexture: src64.colorTex, depthTexture: src64.depthTex, targetTexture: dst64,
            frameIndex: 9 + air.length, near: 200, far: 10000, applyDither: false, ...backdrop,
          });
          enc.copyTextureToBuffer({texture: dst64, origin: [32, 32]},
            {buffer: samples, offset: 256 * air.length}, [1, 1]);
          device.queue.submit([enc.finish()]);
          air.push([pipe.atmosphereDiagnostics.aerialDispatches - before, result.effectiveReset]);
        }
        await samples.mapAsync(GPUMapMode.READ);
        const sampleBytes = new Uint8Array(samples.getMappedRange());
        const pixels = air.map((_, i) => Array.from(sampleBytes.subarray(256*i, 256*i + 3)));
        samples.unmap(); samples.destroy();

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
          contact,
          lamps,
          indexed,
          strips,
          clutter,
          perspective,
          beyond,
          distinct, batchDiffBytes, inlineDiffBytes, air, pixels,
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
      {baseUrl: server.baseUrl, spdWgsl: SPD_HIZ_DEPTH_PYRAMID_WGSL, contactWgsl: TEX_CONTACT_SHADOWS_WGSL},
    );

    assert.equal(gpuRes.ok, true, JSON.stringify(gpuRes));
    const r = gpuRes.result;
    assert.equal(r.valErr, null, `WebGPU validation error: ${r.valErr}`);
    assert.equal(r.oomErr, null, `WebGPU OOM error: ${r.oomErr}`);
    assert.equal(r.distinct, true, 'separate submissions must show each exposure change');
    assert.equal(r.batchDiffBytes, 0, 'combined submission must preserve all three complete images');
    assert.equal(r.inlineDiffBytes, 0, 'inline depth must preserve all three materialized-depth images');
    // SPD 4-mip conservative min-depth exactness (POT & NPOT border!)
    assert.ok(Math.abs(r.spdPot.min1 - 1.5) < 1e-4 && Math.abs(r.spdPot.min4 - 1.5) < 1e-4, `POT SPD wrong: ${JSON.stringify(r.spdPot)}`);
    assert.ok(Math.abs(r.spdNpot.min1 - 2.0) < 1e-4 && Math.abs(r.spdNpot.min4 - 2.0) < 1e-4, `NPOT SPD wrong: ${JSON.stringify(r.spdNpot)}`);
    assert.ok([13/16, 14/16].includes(r.contact[0]) && r.contact[1] === 1, `Thin pillar and clear neighbor: ${r.contact}`);
    assert.deepEqual(r.lamps, [r.contact[0], 1, 1], 'contact rays must stop at the light');
    assert.deepEqual(r.indexed, [1, r.contact[0], r.contact[0], r.contact[0], 1, 1, 1],
      'source IDs survive reactivity, mixed or absent sources cannot shadow combined light');
    for (const [i, strip] of r.strips.entries()) {
      // Project the 48-pixel ray onto its major axis. Ignore the partially
      // covered endpoint, but require a clear ray beyond it.
      const length = Math.floor(48 / Math.hypot(1, i < 4 ? 0 : i < 6 ? 1 : .4));
      const missed = strip.slice(0, length).flatMap(([hit], j) => hit < 1 ? [] : [j + 1]);
      assert.deepEqual(missed, [], `one-pixel blocker missed along strip ${i} at distances ${missed}`);
      assert.ok(strip.every(([, clear]) => clear === 1), `shadow spread onto neighbor of strip ${i}`);
      assert.ok(strip.slice(length + 1).every(([hit]) => hit === 1), `strip ${i} exceeded light reach`);
    }
    assert.ok(r.clutter[0] < 1 && r.clutter[1] === 1, `foreground beside the ray hid its tail: ${r.clutter}`);
    assert.deepEqual(r.perspective, [[10/16, 1], [10/16, 1]], 'projected strips must interpolate ray depth at the blocker');
    assert.deepEqual(r.beyond[0], [1, 1, 1], 'projected sampling must stop before a blocker beyond the lamp');
    const [center, neighbor, outside] = r.beyond[1];
    assert.ok(center < 1 && neighbor < 1 && outside === 1, `long rays must keep their reach: ${r.beyond}`);
    // Zero ingress / zero blit & TSR 0.75x scale
    assert.equal(r.res64ZeroIngress, true);
    assert.deepEqual(r.air, [
      [0, true], [1, true], [0, true], [1, true], [0, true], [0, false],
      [0, true], [0, false], [0, true],
      [0, true], [0, false], [0, true], [1, true],
    ], 'reset when depth availability, sky, compositing or fog changes and preserve stable history');
    assert.notDeepEqual(r.pixels[0], r.pixels[1], 'aerial haze must change the distant surface');
    assert.deepEqual(r.pixels[4], r.pixels[0], 'the previous sky must not contaminate an authored frame');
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
        const velTex = device.createTexture({ size: [w, h, 1], format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
        const outTex = device.createTexture({ size: [hw, hh, 1], format: 'rgba16float', usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC });
        device.queue.writeTexture({ texture: hdrTex }, hdr16, { bytesPerRow: w * 8 }, [w, h, 1]);
        device.queue.writeTexture({ texture: depTex }, depth, { bytesPerRow: w * 4 }, [w, h, 1]);
        device.queue.writeTexture({ texture: normTex }, norm16, { bytesPerRow: w * 8 }, [w, h, 1]);
        device.queue.writeTexture({ texture: velTex }, new Uint16Array(w * h * 4), { bytesPerRow: w * 8 }, [w, h, 1]);

        const uBuf = device.createBuffer({ size: p.uBytes.length, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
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
            { binding: 6, resource: velTex.createView() },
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
        // One bright diagonal tap in a neutral field. Reuse the same textures
        // for both wavelet strides and the spatial-to-temporal variance switch.
        hdr16.fill(0);
        for (let i = 3; i < hdr16.length; i += 4) hdr16[i] = f32ToF16(1);
        hdr16.fill(f32ToF16(0.5), (19*w+19)*4, (19*w+19)*4+3);
        device.queue.writeTexture({texture: hdrTex}, hdr16, {bytesPerRow: w*8}, [w,h]);
        device.queue.writeTexture({texture: depTex}, depth.fill(4), {bytesPerRow: w*4}, [w,h]);
        const filter = async (code, params, resources) => {
          const pipeline = await device.createComputePipelineAsync({layout: 'auto',
            compute: {module: device.createShaderModule({code}), entryPoint: 'main'}});
          device.queue.writeBuffer(uBuf, 0, params);
          const inputs = [{buffer: uBuf}, hdrTex.createView(), velTex.createView(), ...resources, outTex.createView()];
          const group = device.createBindGroup({layout: pipeline.getBindGroupLayout(0),
            entries: inputs.map((resource, binding) => ({resource, binding}))});
          const e = device.createCommandEncoder(), pass = e.beginComputePass();
          pass.setPipeline(pipeline); pass.setBindGroup(0, group); pass.dispatchWorkgroups(4, 4); pass.end();
          e.copyTextureToBuffer({texture: outTex}, {buffer: readBuf, bytesPerRow: 256}, [hw,hh]);
          device.queue.submit([e.finish()]);
          await readBuf.mapAsync(GPUMapMode.READ);
          const data = new Uint16Array(readBuf.getMappedRange()).slice();
          readBuf.unmap();
          return (i, channel) => f16ToF32(data[4*(i*hw+i)+channel]);
        };
        const wave = [], variance = [];
        for (const age of [2, 3]) {
          for (let i = 0; i < hdr16.length; i += 4) hdr16.set([0, 0, f32ToF16(age), f32ToF16(1)], i);
          device.queue.writeTexture({texture: velTex}, hdr16, {bytesPerRow: w*8}, [w,h]);
          const m = await filter(p.moments, new Uint32Array([hw,hh,w,h,hw,hh,0,0]), [velTex.createView(),sampler]);
          variance.push(m(18,3));
          const params = new Uint32Array([hw,hh,w,h,age-1,0,0,0]);
          new Float32Array(params.buffer).set([0.06,4], 6);
          const a = await filter(p.atrous, params, [depTex.createView(),normTex.createView()]);
          wave.push([a(17,0), a(18,0), a(0,0), a(0,3)]);
        }
        for (const r of [hdrTex, depTex, normTex, velTex, outTex, uBuf, readBuf]) r.destroy();
        return {
          wave, variance,
          cornerGi: [cornerR / cornerN, cornerG / cornerN, cornerB / cornerN],
          cornerAo: cornerAo / cornerN,
          openAo: openAo / openN,
        };
      }`,
      {wgsl: SSGI_BITMASK_HALF_RES_WGSL, w, h, hw, hh, uBytes,
        moments: SVGF_TEMPORAL_MOMENTS_WGSL, atrous: SVGF_ATROUS_WAVELET_WGSL},
    );
    assert.equal(gpuRes.ok, true, JSON.stringify(gpuRes));
    const {cornerGi, cornerAo, openAo} = gpuRes.result;
    const {wave, variance} = gpuRes.result;
    assert.ok(Math.abs(variance[0] - 2/81) < 0.0001 && variance[1] === 0, JSON.stringify(variance));
    assert.ok(wave[0][0] === 0 && wave[0][1] > 0 && wave[1][0] > 0 && wave[1][1] === 0, JSON.stringify(wave));
    for (const row of wave) assert.deepEqual(row.slice(2), [0, 1]);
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

test('F3D-VQ2.1 regressions on live Apple Metal-3 GPU: TSR unjitter cancels +j shift, fo_rcas sharpens LDR & HDR safely, and ortho+setViewOffset stays zero-velocity across resize', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-vq21-'));
  const entry = path.join(tmp, 'app.mjs');
  fs.writeFileSync(entry, 'export const mode = "studio";\n', 'utf8');
  const outDir = path.join(tmp, 'built');
  await buildApplication(entry, outDir, {visualPreset: 'studio'});

  const server = await serveDirCors(outDir);
  const session = await launchChromeWebGpuSession();
  try {
    const gpuRes = await session.runGpuScript(
      `async ({ device }, p) => {
        const { createGpuTextureVisualPipeline } = await import(p.baseUrl + '/f3d_visual/gpu_texture_visual_pipeline.mjs');
        device.pushErrorScope('validation');

        function f32ToF16(val) {
          const f = new Float32Array([val]);
          const u = new Uint32Array(f.buffer)[0];
          const sign = (u >> 16) & 0x8000;
          const exp = ((u >> 23) & 0xff) - 127 + 15;
          const mant = (u >> 13) & 0x03ff;
          if (exp <= 0) return sign;
          if (exp >= 31) return sign | 0x7c00;
          return sign | (exp << 10) | mant;
        }
        function f16ToF32(hVal) {
          const s = (hVal & 0x8000) ? -1 : 1;
          const e = (hVal >> 10) & 0x1f;
          const m = hVal & 0x03ff;
          if (e === 0) return s * Math.pow(2, -14) * (m / 1024);
          if (e === 31) return m ? NaN : s * Infinity;
          return s * Math.pow(2, e - 15) * (1 + m / 1024);
        }

        const sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });

        // 1. 1-Frame Vertical-Edge Jitter Cancellation Test (proving 2j doubled-jitter bug is fixed!)
        // True image: linear ramp I_true(x) = clamp((x - 6.0) / 4.0, 0, 1).
        // Under three_scene.mjs:1709 clip shift (+jx, +jy) = (+0.25, 0) px in WebGPU UV space,
        // rendered content shifts RIGHT by +0.25 px: I_jittered(x) = I_true(x - 0.25).
        // Sampling at unjitter_uv = uv + (+0.25 / W) MUST recover I_true(x) exactly!
        const W = 16, H = 16;
        const jx = 0.25;
        const tsrPipe = await device.createComputePipelineAsync({
          layout: 'auto',
          compute: { module: device.createShaderModule({ code: p.tsrWgsl }), entryPoint: 'main' },
        });
        const jit16 = new Uint16Array(W * H * 4);
        const trueAt = x => Math.max(0, Math.min(1, (x - 6.0) / 4.0));
        for (let y = 0; y < H; y++) {
          for (let x = 0; x < W; x++) {
            const v = trueAt(x - jx);
            const i = (y * W + x) * 4;
            const h = f32ToF16(v);
            jit16[i] = h; jit16[i + 1] = h; jit16[i + 2] = h; jit16[i + 3] = f32ToF16(.375);
          }
        }
        const curTex = device.createTexture({ size: [W, H, 1], format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
        const histTex = device.createTexture({ size: [W, H, 1], format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
        const maskTex = device.createTexture({ size: [W, H, 1], format: 'r8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
        const depthDilTex = device.createTexture({ size: [W, H, 1], format: 'r32float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
        const velTex = device.createTexture({ size: [W, H, 1], format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
        const resTex = device.createTexture({ size: [W, H, 1], format: 'rgba16float', usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC });
        device.queue.writeTexture({ texture: curTex }, jit16, { bytesPerRow: W * 8 }, [W, H, 1]);
        device.queue.writeTexture({ texture: velTex }, new Uint16Array(W * H * 4), { bytesPerRow: W * 8 }, [W, H, 1]);
        const prevZ = device.createTexture({size:[W,H], format:'r32float', usage:GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST});
        const nextZ = device.createTexture({size:[W,H], format:'r32float', usage:GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC});
        const uTsr = device.createBuffer({ size: 80, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        const tb = new ArrayBuffer(80);
        const tu = new Uint32Array(tb), tf = new Float32Array(tb);
        tu[0] = W; tu[1] = H; tu[2] = W; tu[3] = H; tu[4] = 0; tu[5] = 1; // reset_history = 1
        tf[6] = 0.06; tf[7] = 0.22; tf[8] = 1.25; tf[9] = jx; tf[10] = 0.0;
        tu[12] = W; tu[13] = H; tu[14] = 0; tu[15] = 0;
        device.queue.writeBuffer(uTsr, 0, tb);
        const bindTsr = (pipeline,prior=prevZ,next=nextZ) => device.createBindGroup({
          layout: pipeline.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uTsr } },
            { binding: 1, resource: curTex.createView() },
            { binding: 2, resource: histTex.createView() },
            { binding: 3, resource: velTex.createView() },
            { binding: 4, resource: sampler },
            { binding: 5, resource: resTex.createView() },
            { binding: 6, resource: maskTex.createView() },
            { binding: 7, resource: depthDilTex.createView() },
            { binding: 8, resource: prior.createView() },
            { binding: 9, resource: next.createView() },
          ],
        });
        const bgTsr = bindTsr(tsrPipe);
        const readTsr = device.createBuffer({ size: 256 * H, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        let enc = device.createCommandEncoder();
        let cp = enc.beginComputePass();
        cp.setPipeline(tsrPipe); cp.setBindGroup(0, bgTsr); cp.dispatchWorkgroups(2, 2, 1); cp.end();
        enc.copyTextureToBuffer({ texture: resTex }, { buffer: readTsr, bytesPerRow: 256 }, [W, H, 1]);
        device.queue.submit([enc.finish()]);
        await readTsr.mapAsync(GPUMapMode.READ);
        const tsrRaw = new Uint16Array(readTsr.getMappedRange());
        const row8 = 8 * 128;
        const resolvedX8 = f16ToF32(tsrRaw[row8 + 8 * 4]); // I_true(8) = 0.5 (old inverted bug yielded 0.375!)
        const expectedX8 = trueAt(8);
        readTsr.unmap();
        // A glint moved left by one pixel. A bright neighbor keeps the old
        // glint inside the variance bounds even on newly exposed black.
        const glint = new Uint16Array([1, 0, 0, 1].map(f32ToF16));
        device.queue.writeTexture({texture: curTex, origin: [2, 3]}, glint, {}, [1, 1]);
        device.queue.writeTexture({texture: histTex, origin: [3, 3]}, glint, {}, [1, 1]);
        // Both center rows see the same current color and zero-initialized history.
        // Only the center pixel on the first row rejects that history.
        const mask = new Uint8Array(W * H);
        mask[8 * W + 8] = 255;
        device.queue.writeTexture({texture: maskTex}, mask, {bytesPerRow: W}, [W, H]);
        tu[5] = 0; tu[11] = 1; tu[15] = 4; // stationary with no depth attachment
        device.queue.writeBuffer(uTsr, 0, tb);
        enc = device.createCommandEncoder();
        cp = enc.beginComputePass();
        cp.setPipeline(tsrPipe); cp.setBindGroup(0, bgTsr); cp.dispatchWorkgroups(2, 2); cp.end();
        enc.copyTextureToBuffer({texture: resTex}, {buffer: readTsr, bytesPerRow: 256}, [W, H]);
        device.queue.submit([enc.finish()]);
        await readTsr.mapAsync(GPUMapMode.READ);
        const pixels = new Uint16Array(readTsr.getMappedRange());
        const trail = f16ToF32(pixels[3 * 128 + 3 * 4]);
        const reactive = f16ToF32(pixels[row8 + 8 * 4]), retained = f16ToF32(pixels[row8 + 128 + 8 * 4]);
        readTsr.unmap();
        // At x=8 the previous UV lies halfway between columns 8 and 9.
        // The camera moved one unit. A mismatched second tap invalidates
        // the entire bilinear support even when the first depth is correct.
        const depths = new Float32Array(W*H).fill(4);
        // On row 5 a foreground surface moved from column 8 to 9. Column
        // 8 must test its own history, even with a closer neighbour at 9.
        depths[5*W+9] = 2;
        const previous = new Float32Array(W*H).fill(5);
        // At fixed UV the camera predicts 5, but this object came from 6.
        previous[2*W+8] = 6;
        depths[2*W+9] = 3.98; // a slightly closer neighbour has unrelated motion
        previous[5*W+8] = 2;
        previous[10*W+9] = 2;
        previous[11*W+10] = 2;
        // The bright outer tap is occluded on row 11 and valid on row 12.
        // Only the latter may contribute the negative Catmull-Rom lobe.
        const history = new Uint16Array(W*H*4).fill(f32ToF16(.4375));
        for (const y of [11,12]) history.fill(f32ToF16(2), (y*W+10)*4, (y*W+11)*4);
        device.queue.writeTexture({texture:histTex}, history, {bytesPerRow:W*8}, [W,H]);
        const speeds = new Uint16Array(4*W*H);
        for (let i=0;i<speeds.length;i+=4) speeds[i]=f32ToF16(-.5/W);
        // A small invalid fraction is recoverable. Changing just the
        // rejected texel from black to bright red cannot tint the result.
        for(const y of [13,14,15]){
          previous[y*W+9]=2;
          speeds[(y*W+8)*4]=f32ToF16(-(y===15 ? .125 : .0625)/W);
          const poison=new Uint16Array([y===13 ? 0 : 100,0,0,1].map(f32ToF16));
          device.queue.writeTexture({texture:histTex,origin:[9,y]},poison,{},[1,1]);
        }
        // Two invalid taps on the right share the missing weight. Test
        // their sum against the cutoff, not just each individual tap.
        for(const y of [0,6]){
          previous[y*W+9]=previous[(y+1)*W+9]=2;
          speeds[(y*W+8)*4]=f32ToF16(-(y ? .125 : .0625)/W);
          speeds[(y*W+8)*4+1]=f32ToF16(-.5/H);
        }
        // The guide's diagonal sample at (1/4,3/4) loses its top right
        // corner. All other taps agree with the current HDR highlight.
        for(const [x,value] of [[1,16384],[12,65504]]){
          const bright=new Uint16Array(4*4*4);
          const rgba=[value,value,value,.375].map(f32ToF16);
          for(let i=0;i<bright.length;i+=4)bright.set(rgba,i);
          for(const texture of [curTex,histTex])
            device.queue.writeTexture({texture,origin:[x,9]},bright,{bytesPerRow:32},[4,4]);
        }
        // A complete half-pixel cross can overflow half precision before
        // the negative lobes are added, even for constant radiance.
        speeds[(10*W+13)*4+1]=f32ToF16(-.5/H);
        previous[10*W+3]=2;
        device.queue.writeTexture({texture:histTex,origin:[3,10]},glint,{},[1,1]);
        speeds[(10*W+2)*4]=f32ToF16(-.25/W);
        speeds[(10*W+2)*4+1]=f32ToF16(-.75/H);
        // Give the variance box a range of HDR values so a dimmer valid
        // sample must actually blend. Its occluded neighbour is black.
        for(const [y,value] of [[3,8192],[4,16384],[5,32768]]){
          const row=new Uint16Array(3*4);
          for(let i=0;i<row.length;i+=4)row.set([value,value,value,.375].map(f32ToF16),i);
          device.queue.writeTexture({texture:curTex,origin:[1,y]},row,{},[3,1]);
        }
        device.queue.writeTexture({texture:histTex,origin:[2,4]},
          new Uint16Array([8192,8192,8192,1,0,0,0,1].map(f32ToF16)),{},[2,1]);
        previous[4*W+3]=2;
        speeds[(4*W+2)*4]=f32ToF16(-.0625/W);
        speeds[(5*W+8)*4] = 0;
        speeds[(5*W+9)*4] = f32ToF16(1/W);
        device.queue.writeTexture({texture:velTex}, speeds, {bytesPerRow:W*8}, [W,H]);
        tu[15]=1; tf[18]=1;
        const edge = [];
        const highlights = [];
        const alpha = [];
        const recorded = [];
        const variants = [tsrPipe];
        if (device.features.has('shader-f16')) variants.push(await device.createComputePipelineAsync({
          layout:'auto',compute:{module:device.createShaderModule({code:p.tsrHalf}),entryPoint:'main'}
        }));
        // Changing world units must not change which surface owns a pixel.
        for (const variant of variants) for (const scale of [1,1/1024]) for(const flags of [1,3]) {
          tu[15]=flags;
          for(const y of [2,3]){
            speeds[(y*W+8)*4]=0;
            speeds[(y*W+8)*4+2]=f32ToF16(6*scale);
          }
          device.queue.writeTexture({texture:velTex}, speeds, {bytesPerRow:W*8}, [W,H]);
          device.queue.writeTexture({texture:depthDilTex}, depths.map(z=>z*scale), {bytesPerRow:W*4}, [W,H]);
          device.queue.writeTexture({texture:prevZ}, previous.map(z=>z*scale), {bytesPerRow:W*4}, [W,H]);
          tf[19]=scale;
          device.queue.writeBuffer(uTsr, 0, tb);
          enc=device.createCommandEncoder(); cp=enc.beginComputePass();
          cp.setPipeline(variant); cp.setBindGroup(0,bindTsr(variant)); cp.dispatchWorkgroups(2,2); cp.end();
          enc.copyTextureToBuffer({texture:resTex}, {buffer:readTsr,bytesPerRow:256}, [W,H]);
          device.queue.submit([enc.finish()]);
          await readTsr.mapAsync(GPUMapMode.READ);
          const edgePixels = new Uint16Array(readTsr.getMappedRange());
          edge.push([9,10,11,12,5,2,3,13,14,15,0,6].map(y=>f16ToF32(edgePixels[y*128+8*4])));
          highlights.push([[2,10],[13,10],[2,4]].map(([x,y])=>{
            const start=y*128+x*4;
            return Array.from(edgePixels.subarray(start,start+4),f16ToF32);
          }));
          alpha.push([8,9,10,11,12,13,14,15].map(y=>f16ToF32(edgePixels[y*128+8*4+3])));
          readTsr.unmap();
          enc = device.createCommandEncoder();
          enc.copyTextureToBuffer({texture:nextZ}, {buffer:readTsr,bytesPerRow:256}, [W,H]);
          device.queue.submit([enc.finish()]);
          await readTsr.mapAsync(GPUMapMode.READ);
          const historyDepths = new Float32Array(readTsr.getMappedRange());
          recorded.push([8,9,10,11].map(y=>historyDepths[y*64+8]/scale));
          readTsr.unmap();
        }
        // A uniform patch isolates depth, reactivity and motion. Inject a
        // flash in one history texel whose clipped color matches exactly.
        const histories=[0,1].map(()=>device.createTexture({size:[W,H],format:'rg32float',usage:15}));
        const ages=[], progressive=[];
        tu[11]=1;tu[15]=1;tf[9]=0;tf[19]=0;
        const flat=new Uint16Array(W*H*4).fill(f32ToF16(.5));
        for(const texture of [curTex,histTex])device.queue.writeTexture({texture},flat,{bytesPerRow:W*8},[W,H]);
        const guide=new Float32Array(W*H).fill(4);
        for(const code of p.aged.slice(0,variants.length)){
          const pipe=await device.createComputePipelineAsync({layout:'auto',compute:{module:device.createShaderModule({code}),entryPoint:'main'}});
          const sequence=[];
          for(let frame=0;frame<6;frame++){
            tu[5]=Number(frame===0 || frame===5);
            guide[4*W+8]=frame===3?8:4;
            device.queue.writeTexture({texture:curTex,origin:[12,2]},
              frame===2?new Uint16Array([0x7c00,0x3800,0x3800,0x3800]):flat.subarray(0,4),{},[1,1]);
            device.queue.writeTexture({texture:histTex,origin:[12,12]},
              frame===3?new Uint16Array([0x5000,0x5000,0x5000,0x3800]):flat.subarray(0,4),{},[1,1]);
            device.queue.writeTexture({texture:histTex,origin:[2,12]},
              frame===2?new Uint16Array([0x7c00,0x7e00,0x3800,0x3800]):flat.subarray(0,4),{},[1,1]);
            speeds.fill(0);
            if(frame===4)speeds[(8*W+7)*4]=f32ToF16(-.5/W);
            device.queue.writeBuffer(uTsr,0,tb);
            device.queue.writeTexture({texture:depthDilTex},guide,{bytesPerRow:W*4},[W,H]);
            device.queue.writeTexture({texture:velTex},speeds,{bytesPerRow:W*8},[W,H]);
            const dest=histories[frame&1];
            enc=device.createCommandEncoder();cp=enc.beginComputePass();
            cp.setPipeline(pipe);cp.setBindGroup(0,bindTsr(pipe,histories[(frame+1)&1],dest));cp.dispatchWorkgroups(2,2);cp.end();
            enc.copyTextureToBuffer({texture:dest},{buffer:readTsr,bytesPerRow:256},[W,H]);
            device.queue.submit([enc.finish()]);await readTsr.mapAsync(1);
            const age=new Float32Array(readTsr.getMappedRange());
            sequence.push([[7,7],[8,8],[8,4],[7,8],[12,12],[2,12],[12,2]].map(([x,y])=>age[y*64+x*2+1]));
            readTsr.unmap();
          }
          ages.push(sequence);
        }
        // Progressive frames take a separate shortcut before reprojection.
        // A bad prior texel or a sanitized invalid sample must not drag
        // the running mean toward black. Zero is valid without depth or
        // on the near plane of an orthographic projection.
        tu[5]=0;tu[14]=7;
        device.queue.writeTexture({texture:histTex,origin:[1,1]},
          new Uint16Array([0x7c00,0x7e00,0x3400,0x3c00,0x3400,0x3400,0x3400,0x3c00,0,0,0,0x3c00]),{},[3,1]);
        for(const variant of variants)for(const flags of [0,1,3]){
          tu[15]=flags;
          device.queue.writeBuffer(uTsr,0,tb);
          device.queue.writeTexture({texture:prevZ,origin:[1,1]},
            new Float32Array([4,flags===1?4:0,-1]),{},[3,1]);
          enc=device.createCommandEncoder();cp=enc.beginComputePass();
          cp.setPipeline(variant);cp.setBindGroup(0,bindTsr(variant,prevZ,nextZ));cp.dispatchWorkgroups(2,2);cp.end();
          enc.copyTextureToBuffer({texture:resTex,origin:[1,1]},{buffer:readTsr},[3,1]);
          device.queue.submit([enc.finish()]);await readTsr.mapAsync(1);
          progressive.push(Array.from(new Uint16Array(readTsr.getMappedRange(),0,12),f16ToF32));
          readTsr.unmap();
        }
        for (const r of [curTex, histTex, maskTex, velTex, resTex, uTsr, readTsr, depthDilTex, prevZ, nextZ,...histories]) r.destroy();

        // 2. LDR + HDR fo_rcas Step-Chart Sharpening Test (proving LDR no-op & HDR halo bugs are fixed!)
        const fusedMod = device.createShaderModule({ code: p.fusedWgsl });
        const fusedPipe = await device.createRenderPipelineAsync({
          layout: 'auto',
          vertex: { module: fusedMod, entryPoint: 'vs_main' },
          fragment: { module: fusedMod, entryPoint: 'fs_main', targets: [{ format: 'rgba16float' }] },
          primitive: { topology: 'triangle-list' },
        });
        const step16 = new Uint16Array(W * H * 4);
        for (let y = 0; y < H; y++) {
          for (let x = 0; x < W; x++) {
            // Top half (y < 8): LDR blurred step [0.2, 0.35, 0.65, 0.8]
            // Bottom half (y >= 8): HDR blurred step [0.25, 0.54, 1.86, 4.0] (symmetric [0.2, 0.35, 0.65, 0.8] in Reinhard space)
            const v = y < 8
              ? (x < 7 ? 0.2 : x === 7 ? 0.35 : x === 8 ? 0.65 : 0.8)
              : (x < 7 ? 0.25 : x === 7 ? 0.54 : x === 8 ? 1.86 : 4.0);
            const i = (y * W + x) * 4;
            const h = f32ToF16(v);
            step16[i] = h; step16[i + 1] = h; step16[i + 2] = h; step16[i + 3] = f32ToF16(1.0);
          }
        }
        const rcasSrc = device.createTexture({ size: [W, H, 1], format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
        const rcasDst = device.createTexture({ size: [W, H, 1], format: 'rgba16float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
        device.queue.writeTexture({ texture: rcasSrc }, step16, { bytesPerRow: W * 8 }, [W, H, 1]);
        const uFused = device.createBuffer({ size: p.fusedUniforms.length, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(uFused, 0, new Uint8Array(p.fusedUniforms));
        const dummyExp = device.createBuffer({ size: 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(dummyExp, 0, new Float32Array([1, 1, 0, 0]));
        const dummyLocal3d = device.createTexture({
          dimension: '3d', size: [1, 1, 1], format: 'rgba16float',
          usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
        });
        const bgFused = device.createBindGroup({
          layout: fusedPipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uFused } },
            { binding: 1, resource: rcasSrc.createView() },
            { binding: 2, resource: rcasSrc.createView() },
            { binding: 3, resource: sampler },
            { binding: 4, resource: { buffer: dummyExp } },
            { binding: 5, resource: dummyLocal3d.createView({ dimension: '3d' }) },
          ],
        });
        const readRcas = device.createBuffer({ size: 256 * H, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        enc = device.createCommandEncoder();
        const rp = enc.beginRenderPass({
          colorAttachments: [{ view: rcasDst.createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
        });
        rp.setPipeline(fusedPipe); rp.setBindGroup(0, bgFused); rp.draw(3); rp.end();
        enc.copyTextureToBuffer({ texture: rcasDst }, { buffer: readRcas, bytesPerRow: 256 }, [W, H, 1]);
        device.queue.submit([enc.finish()]);
        await readRcas.mapAsync(GPUMapMode.READ);
        const rcasRaw = new Uint16Array(readRcas.getMappedRange());
        const ldrCol7 = f16ToF32(rcasRaw[4 * 128 + 7 * 4]);
        const ldrCol8 = f16ToF32(rcasRaw[4 * 128 + 8 * 4]);
        const hdrCol7 = f16ToF32(rcasRaw[12 * 128 + 7 * 4]);
        const hdrCol8 = f16ToF32(rcasRaw[12 * 128 + 8 * 4]);
        readRcas.unmap();
        for (const r of [rcasSrc, rcasDst, uFused, dummyExp, dummyLocal3d, readRcas]) r.destroy();

        // 3. Ortho + asymmetric setViewOffset stationary zero-velocity & SSGI resize/reset test
        const pipe = await createGpuTextureVisualPipeline(device, { visualPreset: 'studio', outputFormat: 'rgba8unorm' });
        const mkScene = (sw, sh) => {
          const cTex = device.createTexture({ size: [sw, sh, 1], format: 'rgba16float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT });
          const dTex = device.createTexture({ size: [sw, sh, 1], format: 'depth32float', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.RENDER_ATTACHMENT });
          const outT = device.createTexture({ size: [sw, sh, 1], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
          const e = device.createCommandEncoder();
          const pass = e.beginRenderPass({
            colorAttachments: [{ view: cTex.createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0.5, g: 0.4, b: 0.3, a: 1 } }],
            depthStencilAttachment: { view: dTex.createView(), depthLoadOp: 'clear', depthStoreOp: 'store', depthClearValue: 0.5 },
          });
          pass.end();
          device.queue.submit([e.finish()]);
          return { cTex, dTex, outT };
        };
        // Exact asymmetric orthographic projection: left=-4.6, right=5.4, bottom=-5.25, top=4.75, near=1, far=101
        // => pm[0]=1/5, pm[5]=1/5, pm[12]=-0.4/5=-0.08, pm[13]=0.25/5=0.05 => projScale=5, projOffset=(+0.4, -0.25)
        const orthoProj = new Float32Array([
          0.2, 0, 0, 0,
          0, 0.2, 0, 0,
          0, 0, -0.01, 0,
          -0.08, 0.05, -0.01, 1,
        ]);
        const s32 = mkScene(32, 32);
        const s48 = mkScene(48, 32);
        let velRes;
        for (let f = 0; f < 3; f++) {
          const cur = f < 2 ? s32 : s48; // Triggers live resize on frame 2!
          const e = device.createCommandEncoder();
          velRes = pipe.executeTextureFrame(e, {
            colorTexture: cur.cTex,
            depthTexture: cur.dTex,
            targetTexture: cur.outT,
            orthographic: true,
            near: 1.0,
            far: 101.0,
            orthoHalfWidth: 5.0,
            orthoHalfHeight: 5.0,
            projScaleX: 5.0,
            projScaleY: 5.0,
            projOffsetX: 0.4,
            projOffsetY: -0.25,
            prevClipFromCurView: orthoProj,
            frameIndex: f,
            resetHistory: f === 0,
          });
          device.queue.submit([e.finish()]);
        }
        const readVel = device.createBuffer({ size: 512 * 32, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        enc = device.createCommandEncoder();
        enc.copyTextureToBuffer({ texture: velRes.velocityTexture }, { buffer: readVel, bytesPerRow: 512 }, [48, 32, 1]);
        device.queue.submit([enc.finish()]);
        await readVel.mapAsync(GPUMapMode.READ);
        const vRaw = new Uint16Array(readVel.getMappedRange());
        let maxAbsVel = 0;
        for (let y = 2; y < 30; y++) {
          for (let x = 2; x < 46; x++) {
            const o = y * 256 + x * 4;
            maxAbsVel = Math.max(maxAbsVel, Math.abs(f16ToF32(vRaw[o])), Math.abs(f16ToF32(vRaw[o + 1])));
          }
        }
        readVel.unmap();

        // One valid object, then X and Y sentinels requiring camera fallback.
        const motion = device.createTexture({ size: [48, 32], format: 'rgba16float',
          usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST });
        device.queue.writeTexture({texture: motion}, new Uint16Array([
          0.25, -0.5, 7, 2, 10, 0, 42, 0, 1, -11, 42, 0,
        ].map(f32ToF16)), {}, [3, 1]);
        const merged = [];
        const pan = orthoProj.slice();
        pan[12] += 0.25;
        for (const prevClipFromCurView of [pan, null]) {
          const e = device.createCommandEncoder();
          const res = pipe.executeTextureFrame(e, {
            colorTexture: s48.cTex, depthTexture: s48.dTex, targetTexture: s48.outT,
            objectMotionTexture: motion, prevClipFromCurView, orthographic: true,
            near: 1, far: 101, projScaleX: 5, projScaleY: 5, projOffsetX: 0.4, projOffsetY: -0.25,
            frameIndex: 3 + merged.length,
          });
          e.copyTextureToBuffer({texture: res.velocityTexture}, {buffer: readVel}, [3, 1]);
          device.queue.submit([e.finish()]);
          await readVel.mapAsync(GPUMapMode.READ);
          merged.push(Array.from(new Uint16Array(readVel.getMappedRange(), 0, 12), f16ToF32));
          readVel.unmap();
        }
        motion.destroy();

        // 5. Logarithmic depth linearization (r186 WebGPU Ulrich vs r186 WebGL Outerra) on live Metal-3 GPU
        // Target z = 10.0 with near = 0.1, far = 1000.0
        const dlinPipe = await device.createComputePipelineAsync({
          layout: 'auto',
          compute: { module: device.createShaderModule({ code: p.depthLinWgsl }), entryPoint: 'main' },
        });
        const runLogDepth = async (rawD, flags) => {
          const dt = device.createTexture({ size: [4, 4, 1], format: 'depth32float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING });
          const lo = device.createTexture({ size: [4, 4, 1], format: 'r32float', usage: GPUTextureUsage.STORAGE_BINDING | GPUTextureUsage.COPY_SRC });
          const u = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
          const rb = device.createBuffer({ size: 256 * 4, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
          const ub = new ArrayBuffer(32);
          const uU = new Uint32Array(ub), uF = new Float32Array(ub);
          uU[0] = 4; uU[1] = 4; uU[2] = flags; uU[3] = 1;
          uF[4] = 0.1; uF[5] = 1000.0;
          device.queue.writeBuffer(u, 0, ub);
          const bg = device.createBindGroup({
            layout: dlinPipe.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: u } },
              { binding: 1, resource: dt.createView({ aspect: 'depth-only' }) },
              { binding: 2, resource: lo.createView() },
            ],
          });
          const e = device.createCommandEncoder();
          const rp = e.beginRenderPass({
            colorAttachments: [],
            depthStencilAttachment: { view: dt.createView(), depthLoadOp: 'clear', depthStoreOp: 'store', depthClearValue: rawD },
          });
          rp.end();
          const cp = e.beginComputePass();
          cp.setPipeline(dlinPipe); cp.setBindGroup(0, bg); cp.dispatchWorkgroups(1, 1, 1); cp.end();
          e.copyTextureToBuffer({ texture: lo }, { buffer: rb, bytesPerRow: 256 }, [4, 4, 1]);
          device.queue.submit([e.finish()]);
          await rb.mapAsync(GPUMapMode.READ);
          const val = new Float32Array(rb.getMappedRange())[0];
          rb.unmap();
          for (const r of [dt, lo, u, rb]) r.destroy();
          return val;
        };
        const dWebGpu = Math.log2(10.0 / 0.1) / Math.log2(1000.0 / 0.1); // 0.5 exact
        const dWebGl = Math.log2(10.0 + 1.0) / Math.log2(1000.0 + 1.0);
        const zLogWebGpu = await runLogDepth(dWebGpu, 4 | 8);
        const zLogWebGl = await runLogDepth(dWebGl, 4 | 16);

        const valErr = await device.popErrorScope();
        pipe.dispose();
        for (const r of [s32.cTex, s32.dTex, s32.outT, s48.cTex, s48.dTex, s48.outT, readVel]) r.destroy();
        return {
          resolvedX8, expectedX8, reactive, retained, trail, edge, recorded, alpha, highlights, ages, progressive,
          ldrCol7, ldrCol8, hdrCol7, hdrCol8,
          maxAbsVel, merged,
          zLogWebGpu, zLogWebGl,
          valErr: valErr ? valErr.message : null,
        };
      }`,
      {
        baseUrl: server.baseUrl,
        tsrWgsl: TEX_TSR_TAA_RESOLVE_WGSL,
        tsrHalf: TEX_TSR_TAA_RESOLVE_F16_WGSL,
        aged: [tsrResolveF32(true),tsrResolveF16(true)],
        fusedWgsl: FUSED_FINAL_OUTPUT_WGSL,
        depthLinWgsl: TEX_DEPTH_LINEARIZE_WGSL,
        fusedUniforms: Array.from(new Uint8Array(packFusedOutputUniforms({
          width: 16, height: 16, exposure: 1.0, toneMappingMode: 0,
          rcasSharpness: 0.0, bloomStrength: 0.0, useAutoExposure: false,
          useDisplayP3: false, applySrgb: false, applyDither: false,
        }))),
      },
      session.features.includes('shader-f16') ? {fresh:true,requiredFeatures:['shader-f16']} : {},
    );

    assert.equal(gpuRes.ok, true, JSON.stringify(gpuRes));
    const r = gpuRes.result;
    assert.equal(r.valErr, null, `WebGPU validation error: ${r.valErr}`);
    // 1. Exact unjitter cancellation (error < 0.01; old inverted bug was off by 0.125!)
    assert.equal(r.reactive, r.resolvedX8);
    assert.equal(r.ages.length,session.features.includes('shader-f16')?2:1);
    assert.equal(r.progressive.length,3*r.ages.length);
    for(const samples of r.progressive)assert.deepEqual(samples,[.5,.5,.5,.5,.28125,.28125,.28125,.5,.5,.5,.5,.5]);
    for(const seq of r.ages){
      assert.deepEqual(seq.map(row=>row[0]),[1,2,3,4,5,1]);
      assert.ok(seq.every(row=>row[1]===1),'reactive history never accumulates');
      assert.deepEqual(seq.map(row=>row[2]),[1,2,3,1,1,1]);
      assert.deepEqual(seq.map(row=>row[4]),[1,2,3,1,2,1],'flash resets only its own pixel');
      assert.deepEqual(seq.map(row=>row[5]),[1,2,1,2,3,1],'non-finite history cannot accumulate');
      assert.deepEqual(seq.map(row=>row[6]),[1,2,1,1,2,1],'an invalid current pixel cannot become valid history');
      assert.ok(seq[4][3]>3.4 && seq[4][3]<3.5,'halfway between ages four and one, attenuated for motion');
    }
    assert.equal(r.edge.length, session.features.includes('shader-f16') ? 8 : 4);
    for (const depths of r.recorded) assert.deepEqual(depths, [4,4,4,4], 'reactive and disoccluded pixels publish current depth');
    for (const values of r.alpha) assert.deepEqual(values, Array(8).fill(.375), 'history cannot overwrite authored alpha');
    for (const [i,[valid, exposed, outer, unoccluded, vacated, axial, wrongObject, dark, red, border, two, both]] of r.edge.entries()) {
      assert.equal(dark,red,'rejected taps must contribute no color');
      assert.ok(valid<red && red<exposed,'partial support must reduce trust');
      assert.equal(border,exposed,'one eighth missing rejects the entire footprint');
      assert.ok(two<exposed && two>valid,'two light taps can be dropped');
      assert.equal(both,exposed,'two missing sixteenths must reject');
      assert.deepEqual(r.highlights[i].slice(0,2),[[16384,16384,16384,.375],[65504,65504,65504,.375]],
        'partial and complete HDR footprints must preserve constant highlights and alpha');
      const [rHdr,gHdr,bHdr,aHdr]=r.highlights[i][2];
      // The rows map to 7/9, 7/8 and 14/15. Clip history to 1.25 standard
      // deviations below the mean, then halve its weight at 1/16 loss.
      const rows=[7/9,7/8,14/15], mean=rows.reduce((a,b)=>a+b)/3;
      const sigma=Math.sqrt(rows.reduce((sum,v)=>sum+(v-mean)**2,0)/3);
      const trust=.5*(1-(.06+.16*.0625/8));
      const mixed=(1-trust)*rows[1]+trust*Math.max(rows[0],mean-1.25*sigma);
      const expected=16384/7*mixed/(1-mixed);
      // Half precision loses some precision in the difference of moments.
      assert.ok(Math.abs(rHdr/expected-1)<(i<4 ? .001 : .04), `HDR blend ${rHdr} vs ${expected}`);
      assert.deepEqual([gHdr,bHdr,aHdr],[rHdr,rHdr,.375]);
      if(i%2===0){
        assert.ok(axial < exposed, 'object depth recovers axial motion despite a closer neighbour');
        assert.equal(wrongObject, exposed, 'camera depth alone cannot validate a moving object');
      }else{
        assert.equal(axial,exposed,'orthographic clip W cannot validate history');
        assert.ok(wrongObject<exposed,'orthographic depth follows the previous view plane');
      }
      assert.equal(vacated, r.resolvedX8, 'exposed background cannot borrow foreground motion');
      assert.equal(exposed, r.resolvedX8, 'a disoccluded bilinear tap rejects history');
      assert.ok(valid < exposed && outer < exposed, 'valid reprojection and safe bilinear fallback reuse history');
      assert.equal(outer, valid, 'a disoccluded outer tap leaves only the bilinear footprint');
      assert.ok(unoccluded < outer, 'the same outer tap at matching depth must affect the reconstruction');
    }
    assert.equal(r.trail, 0, 'a displaced highlight must not persist on exposed black');
    assert.ok(r.retained < r.reactive, 'unmasked pixel should still receive history');
    assert.ok(Math.abs(r.resolvedX8 - r.expectedX8) < 0.01,
      `TSR unjitter must recover I_true(8)=${r.expectedX8}, got ${r.resolvedX8}`);
    // 2. LDR fo_rcas actively sharpens without ringing outside [0.2, 0.8]
    assert.ok(r.ldrCol7 >= 0.2 && r.ldrCol7 < 0.345, `LDR fo_rcas col 7 must sharpen below 0.35 (was dead no-op), got ${r.ldrCol7}`);
    assert.ok(r.ldrCol8 <= 0.8 && r.ldrCol8 > 0.655, `LDR fo_rcas col 8 must sharpen above 0.65 (was dead no-op), got ${r.ldrCol8}`);
    // 3. HDR fo_rcas stays bounded in local [0.25, 4.0] and sharpens cleanly without ringing
    assert.ok(r.hdrCol7 >= 0.25 && r.hdrCol7 < 0.53 && r.hdrCol8 > 1.88 && r.hdrCol8 <= 4.0,
      `HDR fo_rcas must sharpen cleanly within [0.25, 4.0], got col7=${r.hdrCol7}, col8=${r.hdrCol8}`);
    // 4. Stationary asymmetric ortho camera produces exact zero velocity even after live resize
    assert.ok(r.maxAbsVel < 2e-3, `Stationary asymmetric ortho velocity must be ~0, got maxAbsVel=${r.maxAbsVel}`);
    for (const [i, row] of r.merged.entries()) {
      assert.deepEqual(row.slice(0, 4), [0.25, -0.5, 7, 0]);
      for (const j of [4, 8]) {
        assert.ok(Math.abs(row[j] - (i ? 0 : -0.125)) < 0.0001, JSON.stringify(row));
        assert.deepEqual(row.slice(j + 1, j + 4), [0, 0, 0]);
      }
    }
    // 5. Both r186 WebGPU (Ulrich) and WebGL (Outerra) logarithmic depth linearize exact z = 10.0
    assert.ok(Math.abs(r.zLogWebGpu - 10.0) < 0.01, `WebGPU Ulrich log-depth must linearize to 10.0, got ${r.zLogWebGpu}`);
    assert.ok(Math.abs(r.zLogWebGl - 10.0) < 0.01, `WebGL Outerra log-depth must linearize to 10.0, got ${r.zLogWebGl}`);
  } finally {
    await session.close();
    await server.close();
  }
});
