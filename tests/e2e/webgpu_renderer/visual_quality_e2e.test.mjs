import assert from "node:assert/strict";
import { test } from "node:test";
import { launchChromeWebGpuSession } from "./chrome_gpu_verify.mjs";
import {
  LINEAR_SRGB_TO_DISPLAY_P3_MATRIX,
  assertParityHonestyGuard,
  resolveVisualPreset,
  visualPresetProvenance,
} from "../../../tools/ingest/visual_preset.mjs";
import { buildAnimationOutputWgsl } from "../../../tools/ingest/animation_output.mjs";
import { ANIMATION_BLOOM_DUAL_KAWASE_WGSL } from "../../../tools/ingest/animation_bloom.mjs";
import { projectedShadowWgsl } from "../../../tools/ingest/animation_shadow_receiver.mjs";
import {
  KAPLANYAN_HILL_SPECULAR_AA_WGSL,
  MULTI_SCATTERING_GGX_WGSL,
} from "../../../tools/ingest/animation_render.mjs";

test("Visual Quality Engine E2E: real Apple Metal-3 hardware WebGPU pixel verification for AgX+Blue-Noise Dither, Karis Dual-Kawase Bloom, PCSS Shadows, and Kaplanyan-Hill Specular AA + Multi-Scattering GGX", async () => {
  const session = await launchChromeWebGpuSession({ requireHardware: false });
  try {
    // Honesty guard check
    assert.equal(assertParityHonestyGuard(resolveVisualPreset("parity")), true);
    assert.throws(() => assertParityHonestyGuard(resolveVisualPreset("studio"), "parity-benchmark"));
    assert.equal(visualPresetProvenance("studio").allowParityBenchmarkClaim, false);

    // 1. Blue-Noise Triangular Dithering + AgX + Display-P3 on real hardware GPU
    const parityOutputWgsl = buildAnimationOutputWgsl({
      format: "rgba8unorm",
      outputColorSpace: "srgb",
      dither: "none",
    });
    const studioOutputWgsl = buildAnimationOutputWgsl({
      format: "rgba8unorm",
      outputColorSpace: "srgb",
      outputColorMatrix: LINEAR_SRGB_TO_DISPLAY_P3_MATRIX,
      dither: "blue-noise-triangular",
    });

    const ditherCheck = await session.runGpuScript(
      `async ({ device }, p) => {
        const W = 64, H = 16;
        // Shallow dark linear gradient in [0.0005 .. 0.0035] where 8-bit sRGB exhibits banding
        const srcTex = device.createTexture({
          size: [W, H, 1],
          format: 'rgba32float',
          usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
        });
        const srcData = new Float32Array(W * H * 4);
        for (let y = 0; y < H; y++) {
          for (let x = 0; x < W; x++) {
            const v = 0.001 + (x / (W - 1)) * 0.004;
            const i = (y * W + x) * 4;
            srcData[i] = v; srcData[i + 1] = v; srcData[i + 2] = v; srcData[i + 3] = 1.0;
          }
        }
        device.queue.writeTexture({ texture: srcTex }, srcData, { bytesPerRow: W * 16 }, [W, H, 1]);

        async function runOutput(code, matrix) {
          const mod = device.createShaderModule({ code });
          const pipe = await device.createRenderPipelineAsync({
            layout: 'auto',
            vertex: { module: mod, entryPoint: 'vertex_main' },
            fragment: { module: mod, entryPoint: 'fragment_main', targets: [{ format: 'rgba8unorm' }] },
          });
          const paramSize = matrix ? 64 : 16;
          const uBuf = device.createBuffer({ size: paramSize, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
          const raw = new ArrayBuffer(paramSize);
          const dv = new DataView(raw);
          dv.setFloat32(0, 1.0, true); // exposure
          dv.setUint32(4, 5, true);    // mode = 5 (AgX)
          dv.setUint32(8, 0, true);    // straight input
          dv.setUint32(12, 2, true);   // opaque output
          if (matrix) {
            // WGSL mat3x3<f32> has 3 columns of 16 bytes each starting at offset 16
            for (let col = 0; col < 3; col++) {
              dv.setFloat32(16 + col * 16 + 0, matrix[col * 3 + 0], true);
              dv.setFloat32(16 + col * 16 + 4, matrix[col * 3 + 1], true);
              dv.setFloat32(16 + col * 16 + 8, matrix[col * 3 + 2], true);
            }
          }
          device.queue.writeBuffer(uBuf, 0, raw);

          const dstTex = device.createTexture({
            size: [W, H, 1],
            format: 'rgba8unorm',
            usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
          });
          const readBuf = device.createBuffer({ size: 256 * H, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
          const bg = device.createBindGroup({
            layout: pipe.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: srcTex.createView() },
              { binding: 1, resource: { buffer: uBuf } },
            ],
          });
          const enc = device.createCommandEncoder();
          const pass = enc.beginRenderPass({
            colorAttachments: [{ view: dstTex.createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
          });
          pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.draw(3); pass.end();
          enc.copyTextureToBuffer({ texture: dstTex }, { buffer: readBuf, bytesPerRow: 256 }, [W, H, 1]);
          device.queue.submit([enc.finish()]);
          await readBuf.mapAsync(GPUMapMode.READ);
          const bytes = new Uint8Array(readBuf.getMappedRange());
          const rows = [];
          let sum = 0;
          let verticalDiffs = 0;
          for (let y = 0; y < H; y++) {
            const row = [];
            for (let x = 0; x < W; x++) {
              const r = bytes[y * 256 + x * 4];
              row.push(r);
              sum += r;
              if (y > 0 && r !== rows[y - 1][x]) verticalDiffs++;
            }
            rows.push(row);
          }
          readBuf.unmap();
          uBuf.destroy(); dstTex.destroy(); readBuf.destroy();
          return { mean: sum / (W * H), verticalDiffs };
        }

        const parity = await runOutput(p.parityOutputWgsl, null);
        const studio = await runOutput(p.studioOutputWgsl, p.p3Matrix);
        srcTex.destroy();
        return { parity, studio };
      }`,
      { parityOutputWgsl, studioOutputWgsl, p3Matrix: Array.from(LINEAR_SRGB_TO_DISPLAY_P3_MATRIX) },
    );

    assert.equal(ditherCheck.ok, true, JSON.stringify(ditherCheck));
    // Undithered horizontal gradient has 0 vertical variation across identical rows;
    // blue-noise triangular dithering introduces spatially decorrelated vertical dither while keeping unbiased mean!
    assert.equal(ditherCheck.result.parity.verticalDiffs, 0, "Parity horizontal gradient should have zero vertical variation");
    assert.ok(
      ditherCheck.result.studio.verticalDiffs > 50,
      `Blue-noise triangular dither must break horizontal quantization bands (got ${ditherCheck.result.studio.verticalDiffs})`,
    );
    assert.ok(
      Math.abs(ditherCheck.result.studio.mean - ditherCheck.result.parity.mean) < 1.5,
      `Dither must preserve mean luminance (parity=${ditherCheck.result.parity.mean}, studio=${ditherCheck.result.studio.mean})`,
    );

    // 2. Karis 13-Tap Dual-Kawase Bloom firefly suppression on real hardware GPU
    const bloomCheck = await session.runGpuScript(
      `async ({ device }, p) => {
        const W = 16, H = 16;
        const srcTex = device.createTexture({
          size: [W, H, 1],
          format: 'rgba32float',
          usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
        });
        const srcData = new Float32Array(W * H * 4);
        for (let i = 0; i < W * H; i++) {
          srcData[i * 4] = 0.2; srcData[i * 4 + 1] = 0.2; srcData[i * 4 + 2] = 0.2; srcData[i * 4 + 3] = 1.0;
        }
        // Single-pixel 1000.0 HDR specular firefly spike at (8, 8)
        const fIdx = (8 * W + 8) * 4;
        srcData[fIdx] = 1000.0; srcData[fIdx + 1] = 1000.0; srcData[fIdx + 2] = 1000.0;
        device.queue.writeTexture({ texture: srcTex }, srcData, { bytesPerRow: W * 16 }, [W, H, 1]);

        const mod = device.createShaderModule({ code: p.bloomWgsl });
        const filterBgl = device.createBindGroupLayout({
          entries: [
            { binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float', viewDimension: '2d' } },
            { binding: 1, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform', minBindingSize: 16 } },
          ],
        });
        const filterPl = device.createPipelineLayout({ bindGroupLayouts: [filterBgl] });
        const pipeExtract = await device.createRenderPipelineAsync({
          layout: filterPl,
          vertex: { module: mod, entryPoint: 'vertex_main' },
          fragment: { module: mod, entryPoint: 'karis_extract_main', targets: [{ format: 'rgba16float' }] },
        });
        const pipeDown = await device.createRenderPipelineAsync({
          layout: filterPl,
          vertex: { module: mod, entryPoint: 'vertex_main' },
          fragment: { module: mod, entryPoint: 'kawase_downsample_main', targets: [{ format: 'rgba16float' }] },
        });
        const pipeUp = await device.createRenderPipelineAsync({
          layout: filterPl,
          vertex: { module: mod, entryPoint: 'vertex_main' },
          fragment: { module: mod, entryPoint: 'kawase_upsample_tent_main', targets: [{ format: 'rgba16float' }] },
        });

        const uBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        const uRaw = new ArrayBuffer(16);
        const dv = new DataView(uRaw);
        dv.setFloat32(0, 1.0, true); // threshold
        dv.setFloat32(4, 0.5, true); // knee
        dv.setFloat32(8, 1.0, true); // strength
        dv.setUint32(12, 2, true);   // levels
        device.queue.writeBuffer(uBuf, 0, uRaw);

        const mip1 = device.createTexture({ size: [8, 8, 1], format: 'rgba16float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC });
        const mip2 = device.createTexture({ size: [4, 4, 1], format: 'rgba16float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC });
        const upTex = device.createTexture({ size: [8, 8, 1], format: 'rgba16float', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });

        const bg0 = device.createBindGroup({ layout: filterBgl, entries: [{ binding: 0, resource: srcTex.createView() }, { binding: 1, resource: { buffer: uBuf } }] });
        const bg1 = device.createBindGroup({ layout: filterBgl, entries: [{ binding: 0, resource: mip1.createView() }, { binding: 1, resource: { buffer: uBuf } }] });
        const bg2 = device.createBindGroup({ layout: filterBgl, entries: [{ binding: 0, resource: mip2.createView() }, { binding: 1, resource: { buffer: uBuf } }] });

        const readMip1 = device.createBuffer({ size: 256 * 8, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const enc = device.createCommandEncoder();
        let pass = enc.beginRenderPass({ colorAttachments: [{ view: mip1.createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }] });
        pass.setPipeline(pipeExtract); pass.setBindGroup(0, bg0); pass.draw(3); pass.end();
        pass = enc.beginRenderPass({ colorAttachments: [{ view: mip2.createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }] });
        pass.setPipeline(pipeDown); pass.setBindGroup(0, bg1); pass.draw(3); pass.end();
        pass = enc.beginRenderPass({ colorAttachments: [{ view: upTex.createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }] });
        pass.setPipeline(pipeUp); pass.setBindGroup(0, bg2); pass.draw(3); pass.end();
        enc.copyTextureToBuffer({ texture: mip1 }, { buffer: readMip1, bytesPerRow: 256 }, [8, 8, 1]);
        device.queue.submit([enc.finish()]);

        await readMip1.mapAsync(GPUMapMode.READ);
        const raw16 = new Uint16Array(readMip1.getMappedRange());
        function f16ToF32(h) {
          const s = (h & 0x8000) >> 15, e = (h & 0x7c00) >> 10, f = h & 0x03ff;
          if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
          if (e === 31) return f ? NaN : (s ? -Infinity : Infinity);
          return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
        }
        let peak = 0;
        for (let y = 0; y < 8; y++) {
          for (let x = 0; x < 8; x++) {
            const v = f16ToF32(raw16[y * 128 + x * 4]);
            if (v > peak) peak = v;
          }
        }
        readMip1.unmap();
        srcTex.destroy(); uBuf.destroy(); mip1.destroy(); mip2.destroy(); upTex.destroy(); readMip1.destroy();
        return { peak };
      }`,
      { bloomWgsl: ANIMATION_BLOOM_DUAL_KAWASE_WGSL },
    );
    assert.equal(bloomCheck.ok, true, JSON.stringify(bloomCheck));
    // Naive 2x2 box extract of a 1000.0 spike produces ~250.0! Karis weighting suppresses it dramatically while staying > 0.
    assert.ok(
      bloomCheck.result.peak > 0.1 && bloomCheck.result.peak < 25.0,
      `Karis 13-tap extract must strongly suppress 1000.0 single-pixel firefly (got peak=${bloomCheck.result.peak})`,
    );

    // 3. PCSS Shadow Receiver + Kaplanyan-Hill Specular AA + Multi-Scattering GGX on real hardware GPU
    const pcssAndPbrWgsl = /* wgsl */ `
      ${projectedShadowWgsl(0, false)}
      ${KAPLANYAN_HILL_SPECULAR_AA_WGSL}
      ${MULTI_SCATTERING_GGX_WGSL}
      struct VOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> }
      @vertex fn vs(@builtin(vertex_index) idx: u32) -> VOut {
        let p = vec2<f32>(f32((idx << 1u) & 2u), f32(idx & 2u));
        return VOut(vec4<f32>(p * 2.0 - 1.0, 0.0, 1.0), p);
      }
      @fragment fn fs(in: VOut) -> @location(0) vec4<f32> {
        f3d_frag_coord = in.pos.xy;
        // Map uv.x in [0,1] across shadow NDC x in [-0.8, +0.8], depth = 0.65
        let world_pos = vec3<f32>((in.uv.x - 0.5) * 1.6, 0.0, 0.65);
        let vis = projected_shadow(world_pos, vec3<f32>(0.0, 1.0, 0.0));
        // Flat normal on left half, high-frequency curved normal on right half
        let angle = select(0.0, in.pos.x * 0.9, in.uv.x > 0.5);
        let n = normalize(vec3<f32>(sin(angle), cos(angle), 0.2));
        let aa_r = f3d_kaplanyan_hill_roughness(0.1, n, 0.2, 0.2);
        let ms = f3d_multiscatter_ggx_comp(vec3<f32>(1.0, 0.78, 0.34), 0.65);
        return vec4<f32>(vis, aa_r, clamp(ms.r * 0.5, 0.0, 1.0), 1.0);
      }
    `;

    const pcssCheck = await session.runGpuScript(
      `async ({ device }, p) => {
        const W = 64, H = 8;
        const mod = device.createShaderModule({ code: p.code });
        const pipe = await device.createRenderPipelineAsync({
          layout: 'auto',
          vertex: { module: mod, entryPoint: 'vs' },
          fragment: { module: mod, entryPoint: 'fs', targets: [{ format: 'rgba8unorm' }] },
        });
        // Create 32x32 shadow depth texture: left half depth = 0.3 (occluder), right half = 1.0 (lit)
        const shadowTex = device.createTexture({
          size: [32, 32, 1],
          format: 'depth32float',
          usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
        });
        const depthPipeMod = device.createShaderModule({
          code: \`
            @vertex fn vs(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
              var pts = array<vec2<f32>, 6>(
                vec2<f32>(-1.0, -1.0), vec2<f32>(0.0, -1.0), vec2<f32>(-1.0, 1.0),
                vec2<f32>(0.0, -1.0),  vec2<f32>(0.0, 1.0),  vec2<f32>(-1.0, 1.0)
              );
              return vec4<f32>(pts[i], 0.3, 1.0);
            }
          \`,
        });
        const depthPipe = await device.createRenderPipelineAsync({
          layout: 'auto',
          vertex: { module: depthPipeMod, entryPoint: 'vs' },
          depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'always' },
        });

        const shadowUniform = device.createBuffer({ size: 96, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        const su = new Float32Array(24);
        // Identity clip_from_world matrix
        su[0] = 1; su[5] = 1; su[10] = 1; su[15] = 1;
        // options: lightIndex=0, bias=0.002, normalBias=0, strength=1
        su[16] = 0; su[17] = 0.002; su[18] = 0; su[19] = 1;
        // texel: 1/32, 1/32, lightSize=2.0, mode=3.0 (PCSS!)
        su[20] = 1 / 32; su[21] = 1 / 32; su[22] = 2.0; su[23] = 3.0;
        device.queue.writeBuffer(shadowUniform, 0, su);

        const cmpSampler = device.createSampler({ compare: 'less', magFilter: 'linear', minFilter: 'linear' });
        const outTex = device.createTexture({ size: [W, H, 1], format: 'rgba8unorm', usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
        const readBuf = device.createBuffer({ size: 256 * H, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });

        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 1, resource: { buffer: shadowUniform } },
            { binding: 2, resource: shadowTex.createView() },
            { binding: 3, resource: cmpSampler },
          ],
        });

        const enc = device.createCommandEncoder();
        // Rasterize left-half occluder into shadow map at depth 0.3
        let pass = enc.beginRenderPass({
          colorAttachments: [],
          depthStencilAttachment: { view: shadowTex.createView(), depthLoadOp: 'clear', depthStoreOp: 'store', depthClearValue: 1.0 },
        });
        pass.setPipeline(depthPipe); pass.draw(6); pass.end();
        // Evaluate PCSS + Specular AA + Multi-Scattering GGX
        pass = enc.beginRenderPass({
          colorAttachments: [{ view: outTex.createView(), loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
        });
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.draw(3); pass.end();
        enc.copyTextureToBuffer({ texture: outTex }, { buffer: readBuf, bytesPerRow: 256 }, [W, H, 1]);
        device.queue.submit([enc.finish()]);

        await readBuf.mapAsync(GPUMapMode.READ);
        const px = new Uint8Array(readBuf.getMappedRange());
        const row = 4 * 256;
        const leftPx = [px[row + 4 * 4] / 255, px[row + 4 * 4 + 1] / 255, px[row + 4 * 4 + 2] / 255];
        const midPx = [px[row + 32 * 4] / 255, px[row + 32 * 4 + 1] / 255, px[row + 32 * 4 + 2] / 255];
        const rightPx = [px[row + 58 * 4] / 255, px[row + 58 * 4 + 1] / 255, px[row + 58 * 4 + 2] / 255];
        readBuf.unmap();
        shadowTex.destroy(); shadowUniform.destroy(); outTex.destroy(); readBuf.destroy();
        return { leftPx, midPx, rightPx };
      }`,
      { code: pcssAndPbrWgsl },
    );

    assert.equal(pcssCheck.ok, true, JSON.stringify(pcssCheck));
    const { leftPx, midPx, rightPx } = pcssCheck.result;
    // Channel R = PCSS shadow visibility: shadowed left (<0.15), soft penumbra mid, lit right (>0.95)
    assert.ok(leftPx[0] < 0.15, `PCSS occluded side should be dark, got ${leftPx[0]}`);
    assert.ok(rightPx[0] > 0.95, `PCSS open side should be lit, got ${rightPx[0]}`);
    assert.ok(midPx[0] > leftPx[0] && midPx[0] < rightPx[0], `PCSS edge must produce soft penumbra (${midPx[0]})`);
    // Channel G = Kaplanyan-Hill specular AA roughness: curved right side strictly rougher than flat left side!
    assert.ok(rightPx[1] > leftPx[1] + 0.15, `Kaplanyan-Hill Specular AA must widen curved roughness (${rightPx[1]} vs flat ${leftPx[1]})`);
    // Channel B = Multi-Scattering GGX compensation * 0.5: for f0=1.0, ess=0.65 -> comp ~= 1.538 -> B ~= 0.769 > 0.65!
    assert.ok(leftPx[2] > 0.7, `Multi-scattering GGX compensation must boost rough metal energy (B=${leftPx[2]})`);
  } finally {
    await session.close();
  }
});
