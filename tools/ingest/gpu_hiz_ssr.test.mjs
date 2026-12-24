import test from 'node:test';
import assert from 'node:assert/strict';
import {
  SSR_VISUAL_PRESET_POLICY,
  HIZ_SSR_COMPUTE_WGSL,
  HIZ_SSR_HALF_RES_V15_WGSL,
  SPD_HDR_KARIS_PYRAMID_WGSL,
  bilateralUpsampleWgsl,
  packSsrUniforms,
} from './gpu_hiz_ssr.mjs';
import {bilateralUpsampleF16Wgsl} from './gpu_vq_f16_governor.mjs';
import {reflectionProbeResolveWgsl, packReflectionProbeResolveUniforms} from './gpu_reflection_probes.mjs';
import {launchChromeWebGpuSession} from '../../tests/e2e/webgpu_renderer/chrome_gpu_verify.mjs';

test('Hi-Z SSR enforces opt-in visual preset policy and accurately reflects a bright vertical wall on a glossy floor on real Apple Metal-3 GPU', async () => {
  assert.equal(SSR_VISUAL_PRESET_POLICY.isParity, false);
  assert.equal(SSR_VISUAL_PRESET_POLICY.allowParityBenchmarkClaim, false);

  const session = await launchChromeWebGpuSession();
  try {
    const val = await session.verifyWgslModules([
      {name: 'hiz_ssr_compute', code: HIZ_SSR_COMPUTE_WGSL, computeEntryPoints: ['main']},
    ]);
    assert.equal(val.ok, true, JSON.stringify(val));
    assert.equal(val.result[0].ok, true, JSON.stringify(val.result[0]));

    // Build synthetic 32x32 view-space scene (tanHalfFovX = tanHalfFovY = 1.0):
    // - Bright golden wall at z = 3.0 covering x in [10..21], y in [4..15] (upper center)
    // - Glossy floor plane at y_view = -1.0 covering lower half y in [17..31], normal = (0, 1, 0)
    //   - Left/center floor (x < 24): mirror smooth (roughness = 0.0)
    //   - Far-right floor (x >= 24): very rough (roughness = 0.9 > maxRoughness=0.65) -> early-out!
    const W = 32, H = 32;
    const FAR = 100.0;
    const color = new Array(W * H * 4).fill(0);
    const depth = new Array(W * H).fill(FAR);
    const normalRough = new Array(W * H * 4).fill(0);

    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const idx = y * W + x;
        const c = idx * 4;
        const v = (y + 0.5) / H;
        const ndcY = 1.0 - v * 2.0;

        if (x >= 8 && x <= 23 && y >= 4 && y <= 20) {
          // Bright golden emitter wall standing on the floor at z = 2.5 (from y_view=-0.7 up into sky)
          color[c] = 5.0; color[c + 1] = 2.5; color[c + 2] = 0.5; color[c + 3] = 1.0;
          depth[idx] = 2.5;
          normalRough[c] = 0.0; normalRough[c + 1] = 0.0; normalRough[c + 2] = 1.0; normalRough[c + 3] = 0.8;
        } else if (y >= 21) {
          // Horizontal floor at y_view = -1.0 => z = -1.0 / ndcY (for ndcY < 0), z in [1.03, 2.9] in front of wall!
          const zFloor = Math.min(FAR - 1.0, -1.0 / Math.min(ndcY, -0.02));
          color[c] = 0.1; color[c + 1] = 0.1; color[c + 2] = 0.12; color[c + 3] = 1.0;
          depth[idx] = zFloor;
          normalRough[c] = 0.0; normalRough[c + 1] = 1.0; normalRough[c + 2] = 0.0;
          normalRough[c + 3] = x >= 24 ? 0.9 : 0.0;
        } else {
          // Sky background
          color[c] = 0.05; color[c + 1] = 0.08; color[c + 2] = 0.15; color[c + 3] = 1.0;
          depth[idx] = FAR;
        }
      }
    }

    // Build exact 2x2 conservative min-depth Hi-Z buffer (16x16)
    const hw = W >> 1, hh = H >> 1;
    const hiz = new Array(hw * hh).fill(FAR);
    for (let hy = 0; hy < hh; hy++) {
      for (let hx = 0; hx < hw; hx++) {
        const d00 = depth[(hy * 2) * W + (hx * 2)];
        const d10 = depth[(hy * 2) * W + (hx * 2 + 1)];
        const d01 = depth[(hy * 2 + 1) * W + (hx * 2)];
        const d11 = depth[(hy * 2 + 1) * W + (hx * 2 + 1)];
        hiz[hy * hw + hx] = Math.min(d00, d10, d01, d11);
      }
    }

    const uniforms = Array.from(
      new Uint8Array(
        packSsrUniforms({
          width: W,
          height: H,
          tanHalfFovX: 1.0,
          tanHalfFovY: 1.0,
          near: 0.1,
          far: FAR,
          maxSteps: 64,
          thickness: 0.5,
          maxRoughness: 0.65,
          stridePx: 1.0,
          frameIndex: 0,
          edgeFade: 0.1,
        }),
      ),
    );

    const gpuRes = await session.runGpuScript(
      `async ({ device }, p) => {
        const pipe = await device.createComputePipelineAsync({
          layout: 'auto',
          compute: { module: device.createShaderModule({ code: p.wgsl }), entryPoint: 'main' },
        });
        const uB = device.createBuffer({ size: p.uniforms.length, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
        const cB = device.createBuffer({ size: p.color.length * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        const dB = device.createBuffer({ size: p.depth.length * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        const hB = device.createBuffer({ size: p.hiz.length * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        const nB = device.createBuffer({ size: p.normalRough.length * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        const outBytes = p.W * p.H * 16;
        const outB = device.createBuffer({ size: outBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
        const readB = device.createBuffer({ size: outBytes, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        device.queue.writeBuffer(uB, 0, new Uint8Array(p.uniforms));
        device.queue.writeBuffer(cB, 0, new Float32Array(p.color));
        device.queue.writeBuffer(dB, 0, new Float32Array(p.depth));
        device.queue.writeBuffer(hB, 0, new Float32Array(p.hiz));
        device.queue.writeBuffer(nB, 0, new Float32Array(p.normalRough));

        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uB } },
            { binding: 1, resource: { buffer: cB } },
            { binding: 2, resource: { buffer: dB } },
            { binding: 3, resource: { buffer: hB } },
            { binding: 4, resource: { buffer: nB } },
            { binding: 5, resource: { buffer: outB } },
          ],
        });
        const enc = device.createCommandEncoder();
        const pass = enc.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg);
        pass.dispatchWorkgroups(p.W / 8, p.H / 8, 1);
        pass.end();
        enc.copyBufferToBuffer(outB, 0, readB, 0, outBytes);
        device.queue.submit([enc.finish()]);
        await readB.mapAsync(GPUMapMode.READ);
        const pixels = Array.from(new Float32Array(readB.getMappedRange()));
        readB.unmap();
        for (const b of [uB, cB, dB, hB, nB, outB, readB]) b.destroy();
        return pixels;
      }`,
      {W, H, wgsl: HIZ_SSR_COMPUTE_WGSL, uniforms, color, depth, hiz, normalRough},
    );

    assert.equal(gpuRes.ok, true, JSON.stringify(gpuRes));
    const pixels = gpuRes.result;

    // 1. Glossy floor directly in front of the golden wall (y in [23..29], x in [11..20]):
    //    floor z in [1.1..1.8], reflection rays bounce upward & forward directly into the golden wall at z=2.5!
    let goldenHits = 0;
    for (let y = 23; y <= 29; y++) {
      for (let x = 11; x <= 20; x++) {
        const c = (y * W + x) * 4;
        if (pixels[c + 3] > 0.5 && pixels[c] > 4.0 && pixels[c + 1] > 2.0) {
          goldenHits++;
        }
      }
    }
    assert.ok(goldenHits >= 12, `expected glossy floor to reflect golden wall across >=12 pixels, got ${goldenHits}`);

    // 2. High-roughness floor pixel (x=28, y=24, roughness=0.9) MUST early-out to exact zero!
    const roughIdx = (24 * W + 28) * 4;
    assert.deepEqual(pixels.slice(roughIdx, roughIdx + 4), [0, 0, 0, 0]);

    // 3. Sky pixel (x=2, y=2, depth=FAR) MUST output exact zero!
    const skyIdx = (2 * W + 2) * 4;
    assert.deepEqual(pixels.slice(skyIdx, skyIdx + 4), [0, 0, 0, 0]);

    // 4. Orthographic SSR: glossy tilted ortho mirror (normal=(0,0.707,0.707)) reflects overhead bright cyan ceiling!
    const orthoColor = new Float32Array(W * H * 4);
    const orthoDepth = new Float32Array(W * H);
    const orthoNr = new Float32Array(W * H * 4);
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        if (y < 14) {
          // Bright cyan ceiling slightly closer (z=4.85) so ortho reflection ray at z=5.0 has exact diff=+0.15 < thickness=0.5
          orthoDepth[i] = 4.85;
          orthoColor[i * 4 + 0] = 0.0; orthoColor[i * 4 + 1] = 6.0; orthoColor[i * 4 + 2] = 8.0; orthoColor[i * 4 + 3] = 1.0;
          orthoNr[i * 4 + 0] = 0; orthoNr[i * 4 + 1] = -1; orthoNr[i * 4 + 2] = 0; orthoNr[i * 4 + 3] = 0.9;
        } else {
          // Glossy 45-degree mirror slab at z=5.0 facing (0, 0.707, 0.707): parallel +Z ortho view ray reflects straight +Y up into ceiling!
          orthoDepth[i] = 5.0;
          orthoColor[i * 4 + 0] = 0.05; orthoColor[i * 4 + 1] = 0.05; orthoColor[i * 4 + 2] = 0.05; orthoColor[i * 4 + 3] = 1.0;
          orthoNr[i * 4 + 0] = 0; orthoNr[i * 4 + 1] = Math.SQRT1_2; orthoNr[i * 4 + 2] = Math.SQRT1_2; orthoNr[i * 4 + 3] = 0.01;
        }
      }
    }
    const orthoHiz = new Float32Array((W / 2) * (H / 2));
    for (let y = 0; y < H / 2; y++) {
      for (let x = 0; x < W / 2; x++) {
        orthoHiz[y * (W / 2) + x] = y < 7 ? 4.85 : 5.0;
      }
    }
    const orthoUniforms = Array.from(
      new Uint8Array(
        packSsrUniforms({
          width: W, height: H, tanHalfFovX: 4.0, tanHalfFovY: 4.0,
          near: 0.1, far: FAR, maxSteps: 64, thickness: 0.5, maxRoughness: 0.65, stridePx: 1.0,
          orthographic: true,
        }),
      ),
    );
    const orthoRes = await session.runGpuScript(
      `async ({ device }, p) => {
        const pipe = await device.createComputePipelineAsync({
          layout: 'auto',
          compute: { module: device.createShaderModule({ code: p.wgsl }), entryPoint: 'main' },
        });
        const mk = (arr, usage = GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST) => {
          const b = device.createBuffer({ size: arr.byteLength, usage });
          device.queue.writeBuffer(b, 0, arr);
          return b;
        };
        const uB = mk(new Uint8Array(p.uniforms), GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST);
        const cB = mk(new Float32Array(p.color));
        const dB = mk(new Float32Array(p.depth));
        const hB = mk(new Float32Array(p.hiz));
        const nB = mk(new Float32Array(p.nr));
        const outB = device.createBuffer({ size: p.W * p.H * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
        const readB = device.createBuffer({ size: p.W * p.H * 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        const bg = device.createBindGroup({
          layout: pipe.getBindGroupLayout(0),
          entries: [
            { binding: 0, resource: { buffer: uB } },
            { binding: 1, resource: { buffer: cB } },
            { binding: 2, resource: { buffer: dB } },
            { binding: 3, resource: { buffer: hB } },
            { binding: 4, resource: { buffer: nB } },
            { binding: 5, resource: { buffer: outB } },
          ],
        });
        const enc = device.createCommandEncoder();
        const pass = enc.beginComputePass();
        pass.setPipeline(pipe); pass.setBindGroup(0, bg); pass.dispatchWorkgroups(p.W / 8, p.H / 8, 1); pass.end();
        enc.copyBufferToBuffer(outB, 0, readB, 0, p.W * p.H * 16);
        device.queue.submit([enc.finish()]);
        await readB.mapAsync(GPUMapMode.READ);
        const out = Array.from(new Float32Array(readB.getMappedRange()));
        readB.unmap();
        for (const b of [uB, cB, dB, hB, nB, outB, readB]) b.destroy();
        return out;
      }`,
      {W, H, wgsl: HIZ_SSR_COMPUTE_WGSL, uniforms: orthoUniforms, color: Array.from(orthoColor), depth: Array.from(orthoDepth), hiz: Array.from(orthoHiz), nr: Array.from(orthoNr)},
    );
    assert.equal(orthoRes.ok, true, JSON.stringify(orthoRes));
    let cyanHits = 0;
    for (let y = 16; y <= 24; y++) {
      for (let x = 8; x <= 24; x++) {
        const c = (y * W + x) * 4;
        if (orthoRes.result[c + 3] > 0.5 && orthoRes.result[c + 1] > 3.0 && orthoRes.result[c + 2] > 4.0) {
          cyanHits++;
        }
      }
    }
    assert.ok(cyanHits >= 20, `expected orthographic mirror to reflect cyan ceiling across >=20 pixels, got ${cyanHits}`);
  } finally {
    await session.close();
  }
});

test('HDR cone SSR preserves odd borders, filters distant hits and reprojects only valid history', async (t) => {
  const session = await launchChromeWebGpuSession();
  try {
    const upsamplers = [bilateralUpsampleWgsl];
    if (session.features.includes('shader-f16')) upsamplers.push(bilateralUpsampleF16Wgsl);
    const check = await session.runGpuScript((async ({device}, {hdr, ssr, probes, paramsBytes, variants}) => {
      const pipeline = (code, entryPoint) => device.createComputePipelineAsync({
        layout: 'auto', compute: {module: device.createShaderModule({code}), entryPoint},
      });
      const first = await pipeline(hdr, 'main'), tail = await pipeline(hdr, 'tail');
      const trace = await pipeline(ssr, 'main');
      const sampler = device.createSampler({minFilter: 'linear', magFilter: 'linear', mipmapFilter: 'linear'});
      const T = GPUTextureUsage, B = GPUBufferUsage;
      async function run(w, h, which) {
        const history = which === 'history', reflect = history || which === 'reset';
        const encoder = device.createCommandEncoder();
        const params = new Uint32Array(20), f = new Float32Array(params.buffer);
        // Match the live canvas ray budget, depth tolerance and stride.
        params.set([w >> 1, h >> 1, 36, 0]);
        f.set([1, 1, 0.1, 100, 0.35, 0.65, 2, 0.12], 4);
        params.set([history ? 5 : reflect ? 9 : 1, w, h, 6], 12);
        f.set([w, h], 18);
        const buffer = device.createBuffer({size: 80, usage: B.UNIFORM | B.COPY_DST});
        device.queue.writeBuffer(buffer, 0, params);
        function dispatch(pipe, views, x, y, uniform = buffer, second = null) {
          const pass = encoder.beginComputePass();
          pass.setPipeline(pipe);
          pass.setBindGroup(0, device.createBindGroup({layout: pipe.getBindGroupLayout(0),
            entries: [{buffer: uniform}, ...views].map((resource, binding) => ({resource, binding}))}));
          if (second) pass.setBindGroup(1, device.createBindGroup({layout: pipe.getBindGroupLayout(1),
            entries: second.map((resource, binding) => ({resource, binding}))}));
          pass.dispatchWorkgroups(x, y);
          pass.end();
        }
        function input(data, width = w, height = h) {
          const size = [width, height], depth = data instanceof Float32Array;
          const tex = device.createTexture({size, format: depth ? 'r32float' : 'rgba16float', usage: T.TEXTURE_BINDING | T.COPY_DST});
          device.queue.writeTexture({texture: tex}, data, {bytesPerRow: width * (depth ? 4 : 8)}, size);
          return tex.createView();
        }
        const output = (mipLevelCount) => device.createTexture({size: [w >> 1, h >> 1], mipLevelCount,
          format: 'rgba16float', usage: T.STORAGE_BINDING | T.TEXTURE_BINDING | T.COPY_SRC});
        const mips = output(6), views = Array.from({length: 6}, (_, baseMipLevel) => mips.createView({baseMipLevel, mipLevelCount: 1}));
        const colors = new Float16Array(w * h * 4);
        let aux = input(new Float16Array(4), 1, 1);
        if (which === 'white') colors.fill(1);
        if (which === 'corner') colors.fill(1000, -4);
        if (which === 'hot') {
          for (let i = 0; i < colors.length; i += 4) colors.set([100, 50, 25, 1], i);
        }
        if (reflect) {
          // The current emitter straddles x=128. Last frame it was 64 pixels to the left.
          const motionOrEmission = new Float16Array(colors.length);
          for (let i = 0; i < w * h; i++) {
            if (history) motionOrEmission[4 * i] = 0.25;
            if (Math.abs(i % w + 0.5 - (history ? 64 : 128)) < 1) (history ? colors : motionOrEmission)[4 * i] = 1;
          }
          aux = input(motionOrEmission);
        }
        const source = input(colors);
        dispatch(first, [source, ...views.slice(0, 4), aux, sampler], w >> 4, h >> 4);
        dispatch(tail, views.slice(3), w >> 6, h >> 6);
        const texture = reflect ? output(1) : mips;
        const comparisons = [];
        if (reflect) {
          // A 45 degree mirror sends a horizontal ray into the depth step at the emitter.
          const depth = new Float32Array(w * h), normals = new Float16Array(colors.length);
          for (let i = 0; i < depth.length; i++) {
            const r = [0, 0.025, 0.1, 0.2, 0.35][Math.floor(i / w / 12)] ?? 1;
            const wall = i % w >= 128;
            depth[i] = wall ? 1.9 : 2;
            normals.set(wall ? [-1, 0, 0, 1] : [1, 0, 1, r], i * 4);
          }
          const minDepth = input(new Float32Array([1.9]), 1, 1);
          const z = input(depth), nm = input(normals);
          dispatch(trace, [source, z, minDepth, minDepth, nm, sampler,
            texture.createView(), aux, mips.createView()], w >> 4, h >> 4);
          if (history) {
            // Compare the actual half-float store/load boundary against the
            // combined shader. Include both eligible and excluded receivers.
            const uniform = data => {
              const b = device.createBuffer({size: data.byteLength, usage: B.UNIFORM | B.COPY_DST});
              device.queue.writeBuffer(b, 0, data);
              return b;
            };
            const up = new Uint32Array([w, h, w >> 1, h >> 1, 0, 0, 2, 0]);
            new Float32Array(up.buffer).set([0.05, 8], 4);
            const u = uniform(up), rp = uniform(new Uint8Array(paramsBytes));
            const cube = device.createTexture({size: [1,1,6], format: 'rgba16float', usage: T.COPY_DST | T.TEXTURE_BINDING});
            device.queue.writeTexture({texture: cube}, new Float16Array(24).fill(0.5),
              {bytesPerRow: 8, rowsPerImage: 1}, [1,1,6]);
            const flags = new Float16Array(w*h*4);
            for (let i = 1; i < flags.length; i += 8) flags[i] = 8/255;
            const env = [input(flags), cube.createView({dimension: 'cube-array'}), sampler];
            const half = [texture.createView(), z, input(new Float32Array(w*h/4).fill(2), w/2, h/2), nm];
            const full = () => device.createTexture({size: [w,h], format: 'rgba16float',
              usage: T.STORAGE_BINDING | T.TEXTURE_BINDING | T.COPY_SRC});
            const resolve = await pipeline(probes, 'main');
            for (const [single, combined] of variants) {
              const filtered = full(), a = full(), b = full();
              dispatch(await pipeline(single, 'main'), [...half, filtered.createView()], w/8, h/8, u);
              dispatch(resolve, [filtered.createView(), z, nm, ...env, a.createView()], w/8, h/8, rp);
              dispatch(await pipeline(combined, 'main'), [...half, b.createView()], w/8, h/8, u,
                [{buffer: rp}, ...env, views[0]]);
              const read = device.createBuffer({size: w*h*16, usage: B.MAP_READ | B.COPY_DST});
              [a,b].forEach((t,i) => encoder.copyTextureToBuffer({texture:t},
                {buffer:read, offset:i*w*h*8, bytesPerRow:w*8}, [w,h]));
              comparisons.push(read);
            }
          }
        }
        const reads = Array.from({length: texture.mipLevelCount}, (_, mipLevel) => {
          const width = w >> (mipLevel + 1), height = h >> (mipLevel + 1);
          const pitch = Math.ceil(width / 32) * 32;
          const dest = device.createBuffer({size: pitch * height * 8, usage: B.MAP_READ | B.COPY_DST});
          encoder.copyTextureToBuffer({texture, mipLevel}, {buffer: dest, bytesPerRow: pitch * 8}, [width, height]);
          return {dest, width, height, pitch};
        });
        device.queue.submit([encoder.finish()]);
        for (const read of comparisons) {
          await read.mapAsync(GPUMapMode.READ);
          const words = new Uint16Array(read.getMappedRange()), n = w*h*4;
          const first = words.subarray(0,n).findIndex((v,i) => v !== words[n+i]);
          if (first !== -1) throw Error('Reflection mismatch at word ' + first + ': ' + words[first] + ' vs ' + words[n+first]);
          read.unmap(); read.destroy();
        }
        const values = [];
        for (const {dest, width, height, pitch} of reads) {
          await dest.mapAsync(GPUMapMode.READ);
          const pixels = new Float16Array(dest.getMappedRange());
          const rgb = (x, y) => Array.from(pixels.subarray(4 * (y * pitch + x), 4 * (y * pitch + x + 1)));
          if (reflect) {
            for (const y of [3, 9, 15, 21, 27]) values.push([rgb(16, y), rgb(56, y)]);
          } else if (which === 'white') {
            let error = 0;
            for (let y = 0; y < height; y++) for (let x = 0; x < width * 4; x++) {
              error = Math.max(error, Math.abs(pixels[4 * y * pitch + x] - 1));
            }
            values.push(error);
          } else values.push(rgb(width - 1, height - 1));
          dest.unmap();
        }
        return values;
      }
      return {odd: await run(255, 135, 'white'), hd: await run(1920, 1080, 'white'),
        corner: await run(255, 135, 'corner'), hot: await run(255, 135, 'hot'),
        reset: await run(256, 64, 'reset'), history: await run(256, 64, 'history')};
    }).toString(), {hdr: SPD_HDR_KARIS_PYRAMID_WGSL, ssr: HIZ_SSR_HALF_RES_V15_WGSL,
      probes: reflectionProbeResolveWgsl(), variants: upsamplers.map(fn => [fn(false), reflectionProbeResolveWgsl(fn)]),
      paramsBytes: [...new Uint8Array(packReflectionProbeResolveUniforms({
        width: 256, height: 64, hasSsr: true, octahedralNormals: false, maxProbeMip: 0,
        probes: [{position: [0,0,0], boxMin: [-4,-4,-4], boxMax: [4,4,4]}],
      }))]}, upsamplers.length > 1 ? {fresh: true, requiredFeatures: ['shader-f16']} : {});
    assert.ok(check.ok, JSON.stringify(check));
    const {odd, hd, corner, hot, reset, history} = check.result;
    t.diagnostic(JSON.stringify(check.result));
    for (const levels of [odd, hd]) {
      assert.equal(levels.length, 6);
      assert.ok(Math.max(...levels) < 0.02);
    }
    let expected = 1000 / (8 * 1001 + 1);
    for (const [i, [red]] of corner.entries()) {
      if (i) expected /= i < 3 ? 9 : 6;
      assert.ok(Math.abs(red - expected) < expected * 0.01, `corner mip ${i + 1}: ${red} vs ${expected}`);
    }
    const luma = (r, g, b) => 0.2126 * r + 0.7152 * g + 0.0722 * b;
    for (const [r, g, b] of hot) {
      assert.equal(r, 2 * g);
      assert.equal(g, 2 * b);
      assert.ok(Math.abs(luma(r, g, b) - (32 - 256 / luma(100, 50, 25))) < 0.02);
    }
    assert.deepEqual(history, reset, 'velocity must recover the current emitter at every roughness');
    const distant = reset.map(([far]) => far[0]);
    assert.equal(distant[0], 1);
    assert.equal(distant[1], 1);
    for (let i = 2; i < distant.length; i++) {
      const [far, near] = reset[i];
      assert.ok(far[3] > 0.9 && near[3] > 0.9);
      assert.ok(distant[i] > 0 && distant[i] < distant[i - 1] && distant[i] < near[0]);
    }
  } finally {
    await session.close();
  }
});
