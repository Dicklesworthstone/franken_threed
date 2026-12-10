import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import {buildApplication} from './build_application.mjs';
import {rendererRoutePlugin} from './bundler.mjs';
import {packXeGtaoUniforms} from './gpu_xegtao.mjs';
import {createGpuVisualQualityPipeline, extractVisualCameraAndLightParams} from './gpu_visual_pipeline.mjs';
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

test('buildApplication bundles f3d_visual/* ONLY for opt-in studio/cinematic presets (zero bytes added to parity)', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-visual-preset-build-'));
  const entry = path.join(tmp, 'app.mjs');
  fs.writeFileSync(entry, 'export const ok = 1;\n', 'utf8');

  const parityRes = await buildApplication(entry, path.join(tmp, 'out_parity'), {visualPreset: 'parity'});
  assert.equal(parityRes.visualPreset.isParity, true);
  assert.equal(parityRes.emittedFiles.some(f => f.startsWith('f3d_visual/')), false);

  const cinRes = await buildApplication(entry, path.join(tmp, 'out_cinematic'), {
    visualPreset: 'cinematic',
    skyBackdrop: true,
  });
  assert.equal(cinRes.visualPreset.isParity, false);
  assert.equal(cinRes.visualPreset.allowParityBenchmarkClaim, false);
  assert.equal(cinRes.visualPreset.skyBackdrop, true);
  assert.ok(cinRes.emittedFiles.includes('f3d_visual/visual_preset.mjs'));
  assert.ok(cinRes.emittedFiles.includes('f3d_visual/gpu_visual_pipeline.mjs'));
  assert.ok(cinRes.emittedFiles.includes('f3d_visual/gpu_xegtao.mjs'));
  assert.ok(cinRes.emittedFiles.includes('f3d_visual/gpu_taa_rcas.mjs'));
  assert.ok(cinRes.emittedFiles.includes('f3d_visual/gpu_hiz_ssr.mjs'));
  assert.ok(cinRes.emittedFiles.includes('f3d_visual/gpu_atmosphere_froxel.mjs'));
  assert.ok(cinRes.emittedFiles.includes('f3d_visual/animation_postprocess.mjs'));

  // skyBackdrop requires a preset with atmosphere enabled (rejects parity and studio loudly)
  await assert.rejects(
    () => buildApplication(entry, path.join(tmp, 'out_bad_sky_parity'), {visualPreset: 'parity', skyBackdrop: true}),
    /F3D_SKY_BACKDROP_PRESET/,
  );
  await assert.rejects(
    () => buildApplication(entry, path.join(tmp, 'out_bad_sky_studio'), {visualPreset: 'studio', skyBackdrop: true}),
    /F3D_SKY_BACKDROP_PRESET/,
  );

  // rendererRoutePlugin emits visualPreset + skyBackdrop into routed WebGPURenderer facade
  const plugin = rendererRoutePlugin({
    targets: [{url: 'file:///three.webgpu.js', exportName: 'WebGPURenderer'}],
    visualPreset: 'cinematic',
    skyBackdrop: true,
  });
  const loaded = plugin.load('\0f3d-renderer-route:file:///three.webgpu.js');
  assert.ok(loaded.includes('visualPreset: "cinematic", skyBackdrop: true'), `unexpected facade code: ${loaded}`);
});

test('createGpuVisualQualityPipeline executes FULL 12-pass Cinematic + 9-pass Studio pipelines end-to-end with resize & TAA history reset on real Apple Metal-3 GPU', async () => {
  // 1. Parity mode: zero extra pipelines, zero buffers, zero passes dispatched
  const parityPipe = await createGpuVisualQualityPipeline(null, {visualPreset: 'parity'});
  assert.equal(parityPipe.isParity, true);
  assert.equal(parityPipe.allowParityBenchmarkClaim, true);
  assert.deepEqual(parityPipe.activePasses, []);
  assert.deepEqual(parityPipe.jitterForFrame(5), [0, 0]);
  const dummyBuf = {id: 'scene-color'};
  const parityOut = parityPipe.executeFrame(null, {colorBuffer: dummyBuf});
  assert.equal(parityOut.outputBuffer, dummyBuf);
  assert.equal(parityOut.passesDispatched, 0);
  assert.equal(parityPipe.getStats().bufferBytesAllocated, 0);

  // 2. Build a real cinematic application bundle and import f3d_visual/gpu_visual_pipeline.mjs
  //    directly inside Chrome against a live Apple Metal-3 GPUDevice!
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-visual-live-gpu-'));
  const entry = path.join(tmp, 'app.mjs');
  fs.writeFileSync(entry, 'export const app = "cinematic";\n', 'utf8');
  const outDir = path.join(tmp, 'built');
  await buildApplication(entry, outDir, {visualPreset: 'cinematic'});

  const server = await serveDirCors(outDir);
  const session = await launchChromeWebGpuSession();
  try {
    const gpuRes = await session.runGpuScript(
      `async ({ device }, p) => {
        const { createGpuVisualQualityPipeline } = await import(p.baseUrl + '/f3d_visual/gpu_visual_pipeline.mjs');

        // A. Studio pipeline (8 active passes: depth + GTAO + denoise + contact + composite + TAA + RCAS)
        const studio = await createGpuVisualQualityPipeline(device, { visualPreset: 'studio' });

        // B. Cinematic pipeline (12 active passes: adds Hi-Z depth downsample + Hi-Z SSR + Sky Trans/View + Froxel Fog)
        const cinematic = await createGpuVisualQualityPipeline(device, { visualPreset: 'cinematic' });

        function makeSceneInputs(w, h) {
          const pixels = w * h;
          const color = new Float32Array(pixels * 4);
          const rawDepth = new Float32Array(pixels);
          const normalRough = new Float32Array(pixels * 4);
          // Flat mid-ground surface at linear depth ~5.0 with a recessed corner pocket at center
          const near = 0.1, far = 100.0;
          const linToNdc = z => (far * (z - near)) / (z * (far - near));
          for (let y = 0; y < h; y++) {
            for (let x = 0; x < w; x++) {
              const i = y * w + x;
              const isPocket = Math.abs(x - w / 2) < 3 && Math.abs(y - h / 2) < 3;
              const z = isPocket ? 8.0 : 4.0;
              rawDepth[i] = linToNdc(z);
              color[i * 4 + 0] = 0.8;
              color[i * 4 + 1] = 0.7;
              color[i * 4 + 2] = 0.6;
              color[i * 4 + 3] = 1.0;
              // View-space glossy surface facing +Z
              normalRough[i * 4 + 0] = 0.0;
              normalRough[i * 4 + 1] = 0.0;
              normalRough[i * 4 + 2] = 1.0;
              normalRough[i * 4 + 3] = 0.15;
            }
          }
          const mk = arr => {
            const b = device.createBuffer({
              size: arr.byteLength,
              usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
            });
            device.queue.writeBuffer(b, 0, arr);
            return b;
          };
          return {
            colorBuffer: mk(color),
            rawDepthBuffer: mk(rawDepth),
            normalRoughnessBuffer: mk(normalRough),
          };
        }

        // Execute Frame 0, Frame 1 (steady sun -> cached atmosphere LUTs), Frame 1b (moved sun -> sky LUT only), and Frame 2 (resize 33x33)
        const in32 = makeSceneInputs(32, 32);
        const enc0 = device.createCommandEncoder();
        const out0 = cinematic.executeFrame(enc0, { width: 32, height: 32, ...in32, frameIndex: 0 });
        device.queue.submit([enc0.finish()]);

        const enc1 = device.createCommandEncoder();
        const out1 = cinematic.executeFrame(enc1, { width: 32, height: 32, ...in32, frameIndex: 1 });
        const read1 = device.createBuffer({ size: 32 * 32 * 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        enc1.copyBufferToBuffer(out1.outputBuffer, 0, read1, 0, 32 * 32 * 16);
        device.queue.submit([enc1.finish()]);

        // Frame 1b with rotated sunDirection -> re-dispatches sky-view LUT (1 pass) while keeping transmittance LUT cached!
        const enc1b = device.createCommandEncoder();
        const out1b = cinematic.executeFrame(enc1b, {
          width: 32,
          height: 32,
          ...in32,
          sunDirection: [0.6, 0.3, -0.74],
          frameIndex: 2,
        });
        device.queue.submit([enc1b.finish()]);

        // Execute Frame 2 after NPOT resize to 33x33 -> MUST auto-reset TAA history (no black bleed!)
        const in33 = makeSceneInputs(33, 33);
        const enc2 = device.createCommandEncoder();
        const out2 = cinematic.executeFrame(enc2, { width: 33, height: 33, ...in33, frameIndex: 3 });
        const read2 = device.createBuffer({ size: 33 * 33 * 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        enc2.copyBufferToBuffer(out2.outputBuffer, 0, read2, 0, 33 * 33 * 16);
        device.queue.submit([enc2.finish()]);

        // Test enableSkyBackdrop: far-plane pixels (top row rawDepth=1.0) sample live Hillaire Rayleigh sky LUT (B > R)
        const skyColor = new Float32Array(32 * 32 * 4);
        const skyDepth = new Float32Array(32 * 32);
        for (let y = 0; y < 32; y++) {
          for (let x = 0; x < 32; x++) {
            const i = y * 32 + x;
            skyDepth[i] = y < 12 ? 1.0 : 0.96; // top 12 rows = far-plane sky, bottom = ground
            skyColor[i * 4 + 0] = 0.0;
            skyColor[i * 4 + 1] = 0.0;
            skyColor[i * 4 + 2] = 0.0;
            skyColor[i * 4 + 3] = 1.0;
          }
        }
        const skyColBuf = device.createBuffer({ size: skyColor.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        const skyDepBuf = device.createBuffer({ size: skyDepth.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        device.queue.writeBuffer(skyColBuf, 0, skyColor);
        device.queue.writeBuffer(skyDepBuf, 0, skyDepth);
        const encSky = device.createCommandEncoder();
        const outSky = cinematic.executeFrame(encSky, {
          width: 32,
          height: 32,
          colorBuffer: skyColBuf,
          rawDepthBuffer: skyDepBuf,
          enableSkyBackdrop: true,
          sunDirection: [0.0, 0.65, -0.76],
          resetHistory: true,
          frameIndex: 4,
        });
        const readSky = device.createBuffer({ size: 32 * 32 * 16, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
        encSky.copyBufferToBuffer(outSky.outputBuffer, 0, readSky, 0, 32 * 32 * 16);
        device.queue.submit([encSky.finish()]);

        // Also run 1 Studio frame at 32x32
        const encS = device.createCommandEncoder();
        const outS = studio.executeFrame(encS, { width: 32, height: 32, ...in32, frameIndex: 0 });
        device.queue.submit([encS.finish()]);

        await Promise.all([
          device.queue.onSubmittedWorkDone(),
          read1.mapAsync(GPUMapMode.READ),
          read2.mapAsync(GPUMapMode.READ),
          readSky.mapAsync(GPUMapMode.READ),
        ]);
        const f1 = new Float32Array(read1.getMappedRange());
        const f2 = new Float32Array(read2.getMappedRange());
        const fSky = new Float32Array(readSky.getMappedRange());

        let finite1 = true, sum1 = 0;
        for (let i = 0; i < f1.length; i += 4) {
          if (!Number.isFinite(f1[i]) || !Number.isFinite(f1[i + 1]) || !Number.isFinite(f1[i + 2])) finite1 = false;
          sum1 += f1[i] + f1[i + 1] + f1[i + 2];
        }
        let finite2 = true, sum2 = 0;
        for (let i = 0; i < f2.length; i += 4) {
          if (!Number.isFinite(f2[i]) || !Number.isFinite(f2[i + 1]) || !Number.isFinite(f2[i + 2])) finite2 = false;
          sum2 += f2[i] + f2[i + 1] + f2[i + 2];
        }
        const avg1 = sum1 / (32 * 32 * 3);
        const avg2 = sum2 / (33 * 33 * 3);
        const zenithIdx = (2 * 32 + 16) * 4;
        const zenithRgb = [fSky[zenithIdx], fSky[zenithIdx + 1], fSky[zenithIdx + 2]];
        read1.unmap(); read2.unmap(); readSky.unmap();

        const studioStats = studio.getStats();
        const cinStats = cinematic.getStats();
        const studioPasses = studio.activePasses.slice();
        const cinPasses = cinematic.activePasses.slice();
        const jitter0 = cinematic.jitterForFrame(0);

        studio.dispose();
        cinematic.dispose();
        const postDisposeStats = cinematic.getStats();
        for (const b of [
          in32.colorBuffer, in32.rawDepthBuffer, in32.normalRoughnessBuffer,
          in33.colorBuffer, in33.rawDepthBuffer, in33.normalRoughnessBuffer,
          skyColBuf, skyDepBuf, read1, read2, readSky,
        ]) b.destroy();

        return {
          studioPasses,
          cinPasses,
          studioStats,
          cinStats,
          postDisposeStats,
          out0Passes: out0.passesDispatched,
          out1Passes: out1.passesDispatched,
          out1bPasses: out1b.passesDispatched,
          out2Passes: out2.passesDispatched,
          outSPasses: outS.passesDispatched,
          zenithRgb,
          jitter0,
          finite1,
          finite2,
          avg1,
          avg2,
        };
      }`,
      {baseUrl: server.baseUrl},
    );

    assert.equal(gpuRes.ok, true, JSON.stringify(gpuRes));
    const r = gpuRes.result;
    assert.equal(r.studioPasses.length, 9);
    assert.equal(r.cinPasses.length, 12);
    assert.equal(r.outSPasses, 9);
    assert.equal(r.out0Passes, 12);
    assert.equal(r.out1Passes, 10, 'steady-sun frame 1 must cache transmittance + sky-view LUTs (saving 2 passes)');
    assert.equal(r.out1bPasses, 11, 'moved sun must re-run sky-view LUT only while keeping transmittance cached');
    assert.equal(r.out2Passes, 12, 'resize must rebuild atmosphere LUTs cleanly');
    assert.equal(r.cinStats.framesExecuted, 5);
    assert.equal(r.cinStats.passesDispatched, 12 + 10 + 11 + 12 + 12);
    assert.ok(
      r.zenithRgb[2] > r.zenithRgb[0] && r.zenithRgb[2] > 0.05,
      `enableSkyBackdrop must composite physical blue Rayleigh sky (B > R), got rgb=${JSON.stringify(r.zenithRgb)}`,
    );
    assert.ok(r.cinStats.bufferBytesAllocated > 0);
    assert.equal(r.postDisposeStats.bufferBytesAllocated, 0);
    assert.equal(r.finite1, true);
    assert.equal(r.finite2, true);
    assert.ok(r.avg1 > 0.15 && r.avg1 < 2.0, `expected valid non-black HDR output on frame 1, got avg=${r.avg1}`);
    // Resize to 33x33 must auto-reset TAA history (avg2 stays bright, never darkened by zero history!)
    assert.ok(Math.abs(r.avg2 - r.avg1) < 0.12, `resize TAA reset must avoid black bleed: avg1=${r.avg1}, avg2=${r.avg2}`);
    assert.ok(r.jitter0[0] !== 0 || r.jitter0[1] !== 0);
  } finally {
    await session.close();
    await server.close();
  }
});

test('createGpuAnimationPostprocessor executes FULL texture-to-texture Cinematic stack (XeGTAO + Contact + DepthNormals + Hi-Z SSR + Sky/Froxel + TAA/RCAS + Dual-Kawase Bloom + AgX/Dither) vs Parity on real Apple Metal-3 GPU', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-post-cinematic-gpu-'));
  const entry = path.join(tmp, 'app.mjs');
  fs.writeFileSync(entry, 'export const mode = "post-e2e";\n', 'utf8');
  const outDir = path.join(tmp, 'built');
  await buildApplication(entry, outDir, {visualPreset: 'cinematic'});

  const server = await serveDirCors(outDir);
  const session = await launchChromeWebGpuSession();
  try {
    const gpuRes = await session.runGpuScript(
      `async ({ device }, p) => {
        const { createGpuAnimationPostprocessor } = await import(p.baseUrl + '/f3d_visual/animation_postprocess.mjs');

        device.pushErrorScope('out-of-memory');
        device.pushErrorScope('validation');

        // Real 3D scene shader drawing a tilted glossy floor + HDR emissive wall + foreground occluder
        // directly into rgba16float color + depth32float hardware depth attachments.
        const sceneModule = device.createShaderModule({
          label: 'f3d-e2e-3d-scene',
          code: \`
            struct VOut {
              @builtin(position) pos: vec4<f32>,
              @location(0) color: vec3<f32>,
            };
            @vertex fn vs(@builtin(vertex_index) vid: u32) -> VOut {
              // 3 quads (18 vertices) in clip space with distinct depths & HDR radiances
              var p = array<vec3<f32>, 18>(
                // 1. Sloped floor quad (z from 0.85 back to 0.55 front)
                vec3<f32>(-1.0, -1.0, 0.55), vec3<f32>( 1.0, -1.0, 0.55), vec3<f32>( 1.0,  0.1, 0.85),
                vec3<f32>(-1.0, -1.0, 0.55), vec3<f32>( 1.0,  0.1, 0.85), vec3<f32>(-1.0,  0.1, 0.85),
                // 2. Bright HDR emissive back wall (triggers Karis bloom + AgX highlight rolloff)
                vec3<f32>(-0.7,  0.0, 0.82), vec3<f32>( 0.7,  0.0, 0.82), vec3<f32>( 0.7,  0.9, 0.82),
                vec3<f32>(-0.7,  0.0, 0.82), vec3<f32>( 0.7,  0.9, 0.82), vec3<f32>(-0.7,  0.9, 0.82),
                // 3. Foreground occluder block (creates sharp depth crevices for XeGTAO + Contact Shadows)
                vec3<f32>(-0.25, -0.45, 0.42), vec3<f32>( 0.25, -0.45, 0.42), vec3<f32>( 0.25,  0.35, 0.42),
                vec3<f32>(-0.25, -0.45, 0.42), vec3<f32>( 0.25,  0.35, 0.42), vec3<f32>(-0.25,  0.35, 0.42),
              );
              var c = array<vec3<f32>, 3>(
                vec3<f32>(0.55, 0.52, 0.48),
                vec3<f32>(4.5, 2.4, 0.9),
                vec3<f32>(0.35, 0.65, 0.95),
              );
              var out: VOut;
              out.pos = vec4<f32>(p[vid], 1.0);
              out.color = c[vid / 6u];
              return out;
            }
            @fragment fn fs(v: VOut) -> @location(0) vec4<f32> {
              return vec4<f32>(v.color, 1.0);
            }
          \`,
        });
        const scenePipe = await device.createRenderPipelineAsync({
          label: 'f3d-e2e-3d-scene',
          layout: 'auto',
          vertex: { module: sceneModule, entryPoint: 'vs' },
          fragment: { module: sceneModule, entryPoint: 'fs', targets: [{ format: 'rgba16float' }] },
          depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
          primitive: { topology: 'triangle-list' },
        });
        const realScene = {
          render(frame) {
            const enc = device.createCommandEncoder();
            const rp = enc.beginRenderPass({
              colorAttachments: [{
                view: frame.colorView,
                loadOp: frame.loadOp,
                storeOp: 'store',
                clearValue: {
                  r: frame.clearColor[0], g: frame.clearColor[1],
                  b: frame.clearColor[2], a: frame.clearColor[3],
                },
              }],
              depthStencilAttachment: {
                view: frame.depthView,
                depthLoadOp: frame.depthLoadOp,
                depthStoreOp: 'store',
                depthClearValue: 1.0,
              },
            });
            rp.setPipeline(scenePipe);
            rp.draw(18);
            rp.end();
            device.queue.submit([enc.finish()]);
            return this;
          },
          whenIdle() {
            return device.queue.onSubmittedWorkDone();
          },
        };

        const mkTarget = (w, h, format = 'rgba8unorm') => device.createTexture({
          size: { width: w, height: h },
          format,
          usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC | GPUTextureUsage.TEXTURE_BINDING,
        });

        async function readRgba8(tex) {
          const w = tex.width, h = tex.height;
          const bytesPerRow = Math.ceil((w * 4) / 256) * 256;
          const buf = device.createBuffer({
            size: bytesPerRow * h,
            usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
          });
          const enc = device.createCommandEncoder();
          enc.copyTextureToBuffer({ texture: tex }, { buffer: buf, bytesPerRow }, { width: w, height: h });
          device.queue.submit([enc.finish()]);
          await Promise.all([device.queue.onSubmittedWorkDone(), buf.mapAsync(GPUMapMode.READ)]);
          const raw = new Uint8Array(buf.getMappedRange());
          const out = new Uint8Array(w * h * 4);
          for (let y = 0; y < h; y++) {
            out.set(raw.subarray(y * bytesPerRow, y * bytesPerRow + w * 4), y * w * 4);
          }
          buf.unmap();
          buf.destroy();
          return out;
        }

        // 1. Parity baseline
        const parityPost = await createGpuAnimationPostprocessor(device, {
          visualPreset: 'parity',
          output: { format: 'rgba8unorm' },
        });
        const texParity = mkTarget(32, 32);
        parityPost.renderScene(realScene, { target: texParity, frame: { clearColor: [0.05, 0.08, 0.14, 1] } });
        await parityPost.whenIdle();
        const parityPixels = await readRgba8(texParity);
        const parityMeta = parityPost.lastRender;

        // 2. Full Cinematic opt-in stack (3D scene with hardware depth + 2 frames + NPOT 33x33 resize)
        const cinPost = await createGpuAnimationPostprocessor(device, {
          visualPreset: 'cinematic',
          output: { format: 'rgba8unorm' },
        });
        const texCin = mkTarget(32, 32);
        cinPost.renderScene(realScene, { target: texCin, frame: { clearColor: [0.05, 0.08, 0.14, 1] } });
        cinPost.renderScene(realScene, { target: texCin, frame: { clearColor: [0.05, 0.08, 0.14, 1] } });
        await cinPost.whenIdle();
        const cinPixels = await readRgba8(texCin);
        const cinMeta32 = cinPost.lastRender;

        // NPOT resize to 33x33
        const texCin33 = mkTarget(33, 33);
        cinPost.renderScene(realScene, { target: texCin33, frame: { clearColor: [0.05, 0.08, 0.14, 1] } });
        await cinPost.whenIdle();
        const cin33Pixels = await readRgba8(texCin33);

        // 3. Unmanaged depthless render({ source, target }) under Cinematic
        const hdrSrc = mkTarget(32, 32, 'rgba16float');
        {
          const enc = device.createCommandEncoder();
          const rp = enc.beginRenderPass({
            colorAttachments: [{
              view: hdrSrc.createView(),
              loadOp: 'clear',
              storeOp: 'store',
              clearValue: { r: 0.6, g: 0.4, b: 0.25, a: 1.0 },
            }],
          });
          rp.end();
          device.queue.submit([enc.finish()]);
        }
        const texDepthless = mkTarget(32, 32);
        cinPost.render({ source: hdrSrc, target: texDepthless });
        await cinPost.whenIdle();
        const depthlessPixels = await readRgba8(texDepthless);
        const depthlessMeta = cinPost.lastRender;

        const valErr = await device.popErrorScope();
        const oomErr = await device.popErrorScope();

        let sumParity = 0, sumCin = 0, sumDiff = 0, sumCin33 = 0, sumDepthless = 0;
        for (let i = 0; i < parityPixels.length; i += 4) {
          sumParity += parityPixels[i] + parityPixels[i + 1] + parityPixels[i + 2];
          sumCin += cinPixels[i] + cinPixels[i + 1] + cinPixels[i + 2];
          sumDepthless += depthlessPixels[i] + depthlessPixels[i + 1] + depthlessPixels[i + 2];
          sumDiff +=
            Math.abs(parityPixels[i] - cinPixels[i]) +
            Math.abs(parityPixels[i + 1] - cinPixels[i + 1]) +
            Math.abs(parityPixels[i + 2] - cinPixels[i + 2]);
        }
        for (let i = 0; i < cin33Pixels.length; i += 4) {
          sumCin33 += cin33Pixels[i] + cin33Pixels[i + 1] + cin33Pixels[i + 2];
        }
        const n32 = 32 * 32 * 3;
        const n33 = 33 * 33 * 3;

        const cinProvenance = cinPost.visualPreset;
        const cinJitter0 = cinPost.jitterForFrame(0);
        const cinBytesBeforeDispose = cinPost.allocatedBytes;

        parityPost.dispose();
        cinPost.dispose();
        const cinBytesAfterDispose = cinPost.allocatedBytes;
        for (const t of [texParity, texCin, texCin33, hdrSrc, texDepthless]) t.destroy();

        return {
          valErr: valErr ? valErr.message : null,
          oomErr: oomErr ? oomErr.message : null,
          paritySubmissions: parityMeta.postprocessSubmissions,
          parityVisual: parityMeta.visual,
          cinSubmissions: cinMeta32.postprocessSubmissions,
          cinVisualPasses: cinMeta32.visual?.passesDispatched ?? 0,
          cinVisualPreset: cinMeta32.visual?.preset ?? null,
          cinBloomMode: cinMeta32.bloom?.mode ?? null,
          cinProvenance,
          cinJitter0,
          depthlessPasses: depthlessMeta.visual?.passesDispatched ?? 0,
          avgParity: sumParity / n32,
          avgCin: sumCin / n32,
          avgCin33: sumCin33 / n33,
          avgDepthless: sumDepthless / n32,
          meanAbsDiff: sumDiff / n32,
          cinBytesBeforeDispose,
          cinBytesAfterDispose,
        };
      }`,
      {baseUrl: server.baseUrl},
    );

    assert.equal(gpuRes.ok, true, JSON.stringify(gpuRes));
    const r = gpuRes.result;
    assert.equal(r.valErr, null, `WebGPU validation error: ${r.valErr}`);
    assert.equal(r.oomErr, null, `WebGPU OOM error: ${r.oomErr}`);
    assert.equal(r.paritySubmissions, 2);
    assert.equal(r.parityVisual, null);
    assert.equal(r.cinSubmissions, 3);
    assert.equal(r.cinVisualPreset, 'cinematic');
    assert.equal(r.cinVisualPasses, 13); // Frame 2 on steady sun: 15 - 2 cached atmosphere LUT passes = 13!
    assert.equal(r.cinBloomMode, 'dual-kawase-karis');
    assert.equal(r.cinProvenance.isParity, false);
    assert.equal(r.cinProvenance.allowParityBenchmarkClaim, false);
    assert.ok(r.cinJitter0[0] !== 0 || r.cinJitter0[1] !== 0);
    assert.ok(r.depthlessPasses > 0 && r.depthlessPasses < r.cinVisualPasses,
      `depthless render should skip depth passes: depthless=${r.depthlessPasses}, full=${r.cinVisualPasses}`);
    assert.ok(r.avgParity > 20 && r.avgParity < 245, `parity avg out of range: ${r.avgParity}`);
    assert.ok(r.avgCin > 20 && r.avgCin < 245, `cinematic avg out of range: ${r.avgCin}`);
    assert.ok(r.avgCin33 > 20 && r.avgCin33 < 245, `cinematic 33x33 avg out of range: ${r.avgCin33}`);
    assert.ok(r.avgDepthless > 40 && r.avgDepthless < 230, `depthless avg out of range: ${r.avgDepthless}`);
    assert.ok(r.meanAbsDiff > 1.5,
      `cinematic 15-pass + Dual-Kawase + AgX/dither output must measurably differ from parity: diff=${r.meanAbsDiff}`);
    assert.ok(r.cinBytesBeforeDispose > 0);
    assert.equal(r.cinBytesAfterDispose, 0);
  } finally {
    await session.close();
    await server.close();
  }
});

test('createGpuVisualQualityPipeline preserves prior buffers atomically on resize failure, and animation_postprocess honors Dual-Kawase 50% bloom VRAM budget', async () => {
  // 1. Atomic resize failure guarantee (zero leaked candidate buffers, prior res survives intact)
  const createdBuffers = [];
  let failOnBufferNumber = Infinity;
  const mockComputeDevice = {
    limits: {
      maxStorageBufferBindingSize: 128 * 1024 * 1024,
      maxBufferSize: 256 * 1024 * 1024,
    },
    lost: new Promise(() => {}),
    createShaderModule: d => d,
    createComputePipelineAsync: async d => ({...d, getBindGroupLayout: () => ({})}),
    createRenderPipelineAsync: async d => ({...d, getBindGroupLayout: () => ({})}),
    createBindGroup: d => d,
    createBuffer(d) {
      if (createdBuffers.length + 1 === failOnBufferNumber) {
        throw new Error('injected resize OOM');
      }
      const b = {label: d.label, size: d.size, destroyed: 0, destroy() { this.destroyed += 1; }};
      createdBuffers.push(b);
      return b;
    },
    queue: {writeBuffer() {}, submit() {}},
  };
  const mockEnc = {
    beginComputePass: () => ({setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {}}),
  };
  const pipe = await createGpuVisualQualityPipeline(mockComputeDevice, {visualPreset: 'studio'});
  const dummyColor = {id: 'c'};
  const dummyDepth = {id: 'd'};

  // Frame 0 at 16x16 succeeds cleanly
  pipe.executeFrame(mockEnc, {width: 16, height: 16, colorBuffer: dummyColor, rawDepthBuffer: dummyDepth});
  const firstCount = createdBuffers.length;
  assert.ok(firstCount > 10);
  assert.ok(createdBuffers.every(b => b.destroyed === 0));
  const bytesAt16 = pipe.getStats().bufferBytesAllocated;

  // Frame 1 resize to 32x32 fails partway through allocation (on 5th new buffer)
  failOnBufferNumber = firstCount + 5;
  assert.throws(
    () => pipe.executeFrame(mockEnc, {width: 32, height: 32, colorBuffer: dummyColor, rawDepthBuffer: dummyDepth}),
    /injected resize OOM/,
  );
  // Every partial 32x32 candidate buffer MUST be destroyed; every prior 16x16 buffer MUST remain intact!
  const priorBuffers = createdBuffers.slice(0, firstCount);
  const partialBuffers = createdBuffers.slice(firstCount);
  assert.equal(partialBuffers.length, 4);
  assert.ok(partialBuffers.every(b => b.destroyed === 1), 'partial candidate buffers must be destroyed on throw');
  assert.ok(priorBuffers.every(b => b.destroyed === 0), 'prior working buffers must stay alive on failed resize');
  assert.equal(pipe.getStats().bufferBytesAllocated, bytesAt16);

  // Subsequent frame at original 16x16 still executes cleanly with zero new allocations!
  failOnBufferNumber = Infinity;
  pipe.executeFrame(mockEnc, {width: 16, height: 16, colorBuffer: dummyColor, rawDepthBuffer: dummyDepth});
  assert.equal(createdBuffers.length, firstCount + 4);
  pipe.dispose();
  assert.ok(priorBuffers.every(b => b.destroyed === 1));

  // 2. Dual-Kawase maxBytes budget fix in animation_postprocess.mjs
  const {createGpuAnimationPostprocessor} = await import('./animation_postprocess.mjs');
  const {gpuPostprocessFixture} = await import('./fixtures/animation/gpu_postprocess_fixture.mjs');
  // For 16x8 with 3 levels:
  //   intermediate rgba16float = 16*8*8 = 1024B
  //   uniforms = 32B
  //   separable-box 3 levels: (8*4 + 4*2 + 2*1)*16 = 42*16 = 672B -> total = 1728B
  //   dual-kawase-karis 3 levels: (8*4 + 4*2 + 2*1)*8 = 42*8 = 336B -> total = 1392B
  const tightBudget = 1500;
  const fDual = gpuPostprocessFixture();
  const postDual = await createGpuAnimationPostprocessor(fDual.device, {
    maxBytes: tightBudget,
    output: {format: 'rgba8unorm'},
    bloom: {levels: 3, mode: 'dual-kawase-karis'},
  });
  postDual.render({source: fDual.texture(16, 8), target: fDual.texture(16, 8, 'rgba8unorm')});
  assert.equal(postDual.allocatedBytes, 1392);
  await postDual.whenIdle();
  postDual.dispose();

  const fSep = gpuPostprocessFixture();
  const postSep = await createGpuAnimationPostprocessor(fSep.device, {
    maxBytes: tightBudget,
    output: {format: 'rgba8unorm'},
    bloom: {levels: 3, mode: 'separable-box'},
  });
  assert.throws(
    () => postSep.render({source: fSep.texture(16, 8), target: fSep.texture(16, 8, 'rgba8unorm')}),
    {code: 'ANIMATION_POSTPROCESS_LIMIT'},
  );
  postSep.dispose();
});

test('createGpuHdrCanvasRenderer wires FULL live Cinematic visual pipeline + Dual-Kawase Bloom + AgX/Dither onto real WebGPU canvas and preserves dither across prepare()', async () => {
  const ingestDir = path.dirname(new URL(import.meta.url).pathname);
  const server = await serveDirCors(ingestDir);
  const session = await launchChromeWebGpuSession();
  try {
    const gpuRes = await session.runGpuScript(
      `async ({ device }, p) => {
        const { createGpuHdrCanvasRenderer } = await import(p.baseUrl + '/gpu_hdr_canvas.mjs');

        device.pushErrorScope('out-of-memory');
        device.pushErrorScope('validation');

        const makeSceneFactory = (dev) => {
          const mod = dev.createShaderModule({
            label: 'f3d-hdr-canvas-e2e-scene',
            code: \`
              struct VOut { @builtin(position) pos: vec4<f32>, @location(0) color: vec3<f32> };
              @vertex fn vs(@builtin(vertex_index) vid: u32) -> VOut {
                var pts = array<vec3<f32>, 12>(
                  vec3<f32>(-1.0, -1.0, 0.70), vec3<f32>( 1.0, -1.0, 0.70), vec3<f32>( 1.0,  0.2, 0.88),
                  vec3<f32>(-1.0, -1.0, 0.70), vec3<f32>( 1.0,  0.2, 0.88), vec3<f32>(-1.0,  0.2, 0.88),
                  vec3<f32>(-0.4, -0.3, 0.45), vec3<f32>( 0.4, -0.3, 0.45), vec3<f32>( 0.4,  0.6, 0.45),
                  vec3<f32>(-0.4, -0.3, 0.45), vec3<f32>( 0.4,  0.6, 0.45), vec3<f32>(-0.4,  0.6, 0.45),
                );
                var cols = array<vec3<f32>, 2>(vec3<f32>(0.5, 0.5, 0.55), vec3<f32>(3.8, 2.0, 0.8));
                var out: VOut;
                out.pos = vec4<f32>(pts[vid], 1.0);
                out.color = cols[vid / 6u];
                return out;
              }
              @fragment fn fs(v: VOut) -> @location(0) vec4<f32> { return vec4<f32>(v.color, 1.0); }
            \`,
          });
          return async (d, opts) => {
            const pipe = await d.createRenderPipelineAsync({
              layout: 'auto',
              vertex: { module: mod, entryPoint: 'vs' },
              fragment: { module: mod, entryPoint: 'fs', targets: [{ format: opts.format }] },
              depthStencil: opts.depthFormat
                ? { format: opts.depthFormat, depthWriteEnabled: true, depthCompare: 'less' }
                : undefined,
              primitive: { topology: 'triangle-list' },
            });
            return {
              render(_input, frame) {
                const enc = d.createCommandEncoder();
                const rp = enc.beginRenderPass({
                  colorAttachments: [{
                    view: frame.colorView,
                    loadOp: 'clear',
                    storeOp: 'store',
                    clearValue: { r: 0.04, g: 0.06, b: 0.1, a: 1.0 },
                  }],
                  ...(frame.depthView ? {
                    depthStencilAttachment: {
                      view: frame.depthView,
                      depthLoadOp: 'clear',
                      depthStoreOp: 'store',
                      depthClearValue: 1.0,
                    },
                  } : {}),
                });
                rp.setPipeline(pipe);
                rp.draw(12);
                rp.end();
                d.queue.submit([enc.finish()]);
              },
              whenIdle() { return d.queue.onSubmittedWorkDone(); },
              dispose() {},
            };
          };
        };

        const canvas = document.createElement('canvas');
        canvas.width = 32;
        canvas.height = 32;
        document.body.appendChild(canvas);

        // Count createRenderPipelineAsync calls across prepare() to confirm dither preservation prevents redundant recompile!
        let renderPipeCalls = 0;
        const origCreateRp = device.createRenderPipelineAsync.bind(device);
        device.createRenderPipelineAsync = (...args) => {
          renderPipeCalls++;
          return origCreateRp(...args);
        };

        const cinCanvas = await createGpuHdrCanvasRenderer(canvas, makeSceneFactory(device), {
          device,
          visualPreset: 'cinematic',
          reversedDepthBuffer: false,
          renderTarget: { format: 'rgba16float', depthFormat: 'depth32float', sampleCount: 1 },
          target: { width: 32, height: 32 },
        });
        const mockSceneInput = {
          camera: {
            isPerspectiveCamera: true,
            fov: 45,
            zoom: 1,
            near: 0.5,
            far: 500,
            matrixWorld: { elements: [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,2,10,1] },
            matrixWorldInverse: { elements: [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,-2,-10,1] },
          },
          scene: {
            visible: true,
            children: [{
              visible: true,
              isDirectionalLight: true,
              intensity: 2.5,
              position: { x: 6, y: 10, z: 4 },
              target: { position: { x: 0, y: 0, z: 0 } },
            }],
          },
        };
        cinCanvas.render(mockSceneInput);
        await cinCanvas.whenIdle();
        const diag1 = cinCanvas.diagnostics.renderer;

        // No-op prepare with same profile MUST NOT recompile output pipeline (dither must stay preserved!)
        const pipesBeforePrepare = renderPipeCalls;
        await cinCanvas.prepare({ outputColorSpace: 'srgb', sourceOutput: false });
        const pipesAfterPrepare = renderPipeCalls;

        // Resize to NPOT 33x33 with OrthographicCamera + render cleanly
        cinCanvas.resize(33, 33);
        cinCanvas.render({
          camera: {
            isOrthographicCamera: true,
            left: -5, right: 5, top: 5, bottom: -5, zoom: 1, near: 0.2, far: 80,
          },
          scene: mockSceneInput.scene,
        });
        await cinCanvas.whenIdle();
        const diag2 = cinCanvas.diagnostics.renderer;

        // Also test 4x MSAA Cinematic canvas (antialias: true -> sampleCount: 4 -> texture_depth_multisampled_2d!)
        const msaaCanvas = document.createElement('canvas');
        msaaCanvas.width = 32;
        msaaCanvas.height = 32;
        document.body.appendChild(msaaCanvas);
        const msaaSceneFactory = async (d, opts) => {
          const mod = d.createShaderModule({
            label: 'f3d-hdr-canvas-msaa-scene',
            code: \`
              @vertex fn vs(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
                var pts = array<vec3<f32>, 3>(vec3<f32>(-0.8, -0.8, 0.5), vec3<f32>(0.8, -0.8, 0.5), vec3<f32>(0.0, 0.8, 0.5));
                return vec4<f32>(pts[vid], 1.0);
              }
              @fragment fn fs() -> @location(0) vec4<f32> { return vec4<f32>(1.5, 0.9, 0.4, 1.0); }
            \`,
          });
          const pipe = await d.createRenderPipelineAsync({
            layout: 'auto',
            vertex: { module: mod, entryPoint: 'vs' },
            fragment: { module: mod, entryPoint: 'fs', targets: [{ format: opts.format }] },
            depthStencil: opts.depthFormat
              ? { format: opts.depthFormat, depthWriteEnabled: true, depthCompare: 'less' }
              : undefined,
            multisample: { count: opts.sampleCount ?? 1 },
            primitive: { topology: 'triangle-list' },
          });
          const receivedJitters = [];
          return {
            render(_input, frame, _fb, _db, taaJitter) {
              receivedJitters.push(taaJitter ?? null);
              const enc = d.createCommandEncoder();
              const rp = enc.beginRenderPass({
                colorAttachments: [{
                  view: frame.colorView,
                  ...(frame.resolveTarget ? { resolveTarget: frame.resolveTarget } : {}),
                  loadOp: 'clear',
                  storeOp: 'store',
                  clearValue: { r: 0.02, g: 0.03, b: 0.05, a: 1 },
                }],
                ...(frame.depthView ? {
                  depthStencilAttachment: {
                    view: frame.depthView,
                    depthLoadOp: 'clear',
                    depthStoreOp: 'store',
                    depthClearValue: 1.0,
                  },
                } : {}),
              });
              rp.setPipeline(pipe);
              rp.draw(3);
              rp.end();
              d.queue.submit([enc.finish()]);
            },
            async whenIdle() { await d.queue.onSubmittedWorkDone(); },
            dispose() {},
            get diagnostics() { return { receivedJitters }; },
          };
        };
        const msaaCin = await createGpuHdrCanvasRenderer(msaaCanvas, msaaSceneFactory, {
          device,
          visualPreset: 'cinematic',
          skyBackdrop: true,
          renderTarget: { format: 'rgba16float', depthFormat: 'depth24plus', sampleCount: 4 },
        });
        msaaCin.render(mockSceneInput);
        await msaaCin.whenIdle();
        const msaaDiag = msaaCin.diagnostics.renderer;
        msaaCin.dispose();

        // Also test 4x MSAA on the default texture-native Cinematic pipeline (SSGI + 4-mip SPD Hi-Z + SSR + Auto-Exposure)!
        const msaaTexCin = await createGpuHdrCanvasRenderer(msaaCanvas, msaaSceneFactory, {
          device,
          visualPreset: 'cinematic',
          renderTarget: { format: 'rgba16float', depthFormat: 'depth24plus', sampleCount: 4 },
        });
        msaaTexCin.render(mockSceneInput);
        await msaaTexCin.whenIdle();
        const msaaTexDiag = msaaTexCin.diagnostics.renderer;
        msaaTexCin.dispose();
        msaaCanvas.remove();

        device.createRenderPipelineAsync = origCreateRp;
        cinCanvas.dispose();
        canvas.remove();

        const valErr = await device.popErrorScope();
        const oomErr = await device.popErrorScope();

        return {
          valErr: valErr ? valErr.message : null,
          oomErr: oomErr ? oomErr.message : null,
          visualPreset: diag1.visualPreset,
          visualPipelineKind1: diag1.visualPipelineKind,
          visualPipelineKindMsaaSky: msaaDiag.visualPipelineKind,
          visualPipelineKindMsaaTex: msaaTexDiag.visualPipelineKind,
          autoExposureEnabled: diag1.autoExposureEnabled,
          visualPasses1: diag1.visualPasses,
          visualPasses2: diag2.visualPasses,
          msaaVisualPasses: msaaDiag.visualPasses,
          msaaTexVisualPasses: msaaTexDiag.visualPasses,
          msaaReceivedJitters: msaaDiag.scene?.receivedJitters ?? [],
          visualBloomMode: diag1.visualBloomMode,
          defaultToneMapping: diag1.defaults.toneMapping,
          pipesBeforePrepare,
          pipesAfterPrepare,
        };
      }`,
      {baseUrl: server.baseUrl},
    );

    assert.equal(gpuRes.ok, true, JSON.stringify(gpuRes));
    const r = gpuRes.result;
    assert.equal(r.valErr, null, `WebGPU validation error: ${r.valErr}`);
    assert.equal(r.oomErr, null, `WebGPU OOM error: ${r.oomErr}`);
    assert.equal(r.visualPreset, 'cinematic');
    assert.equal(r.visualPipelineKind1, 'texture-native');
    assert.equal(r.visualPipelineKindMsaaTex, 'texture-native');
    assert.equal(r.visualPipelineKindMsaaSky, 'buffer-legacy');
    assert.equal(r.autoExposureEnabled, true);
    assert.equal(r.visualPasses1, 13, `expected 13 live texture-native visual GPU passes on canvas, got ${r.visualPasses1}`);
    assert.equal(r.visualPasses2, 13, `expected 13 live texture-native visual GPU passes after 33x33 resize, got ${r.visualPasses2}`);
    assert.equal(r.msaaTexVisualPasses, 13, `4x MSAA texture-native Cinematic canvas must run ALL 13 passes via texture_depth_multisampled_2d, got ${r.msaaTexVisualPasses}`);
    assert.equal(r.msaaVisualPasses, 15, `4x MSAA Cinematic skyBackdrop canvas must run ALL 15 depth-enabled atmosphere/froxel passes, got ${r.msaaVisualPasses}`);
    assert.equal(r.msaaReceivedJitters.length, 1);
    assert.ok(
      Array.isArray(r.msaaReceivedJitters[0]) &&
        r.msaaReceivedJitters[0].length === 4 &&
        r.msaaReceivedJitters[0][2] === 32 &&
        r.msaaReceivedJitters[0][3] === 32,
      `Cinematic HDR canvas must pass live Halton TAA jitter [jx, jy, w, h] into scene renderer, got ${JSON.stringify(r.msaaReceivedJitters)}`,
    );
    assert.equal(r.visualBloomMode, 'dual-kawase-karis');
    assert.equal(r.defaultToneMapping, 'agx');
    assert.equal(
      r.pipesAfterPrepare,
      r.pipesBeforePrepare,
      `prepare() with unchanged profile must preserve dither and not recompile output pipeline (${r.pipesBeforePrepare} -> ${r.pipesAfterPrepare})`,
    );
  } finally {
    await session.close();
    await server.close();
  }
});

test('extractVisualCameraAndLightParams extracts exact Perspective/Ortho projection, view-space DirectionalLight, and TAA camera-cut resetHistory', () => {
  const state = {initialized: false};
  const camA = {
    isPerspectiveCamera: true,
    fov: 45,
    zoom: 1,
    near: 0.5,
    far: 500,
    // Camera rotated +90 deg around Y (looks down -X):
    // col0=(0,0,-1), col1=(0,1,0), col2=(1,0,0), pos=(0,0,0)
    // matrixWorldInverse = transpose of rotation: col0=(0,0,1), col1=(0,1,0), col2=(-1,0,0)
    matrixWorld: {elements: [0, 0, -1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1]},
    matrixWorldInverse: {elements: [0, 0, 1, 0, 0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 0, 1]},
  };
  const scene = {
    visible: true,
    children: [
      {visible: false, isDirectionalLight: true, intensity: 99, position: {x: 0, y: -1, z: 0}},
      {visible: true, isDirectionalLight: true, intensity: 3, position: {x: 1, y: 0, z: 0}, target: {position: {x: 0, y: 0, z: 0}}},
    ],
  };
  const r0 = extractVisualCameraAndLightParams({camera: camA, scene}, state);
  assert.equal(r0.orthographic, false);
  assert.equal(r0.near, 0.5);
  assert.equal(r0.far, 500);
  assert.ok(Math.abs(r0.fovYRadians - Math.PI / 4) < 1e-6);
  assert.equal(r0.resetHistory, true, 'first frame must reset TAA history');
  assert.deepEqual(r0.sunDirection, [1, 0, 0]);
  // World +X rotated by matrixWorldInverse -> view +Z (behind camera)
  assert.ok(Math.abs(r0.lightViewDir[2] - 1) < 1e-6 && Math.abs(r0.lightViewDir[0]) < 1e-6);

  // Small smooth motion -> NO TAA history reset
  camA.matrixWorld.elements[12] = 0.2;
  const r1 = extractVisualCameraAndLightParams({camera: camA, scene}, state);
  assert.equal(r1.resetHistory, false, 'smooth camera motion must preserve TAA history');

  // Camera teleport (> 5 units) -> MUST trigger TAA history reset
  camA.matrixWorld.elements[12] = 25.0;
  const r2 = extractVisualCameraAndLightParams({camera: camA, scene}, state);
  assert.equal(r2.resetHistory, true, 'camera teleport must trigger TAA history reset');

  // Switch to OrthographicCamera -> extracts orthoHalfWidth/Height and resets TAA history
  const camOrtho = {isOrthographicCamera: true, left: -8, right: 8, top: 4, bottom: -4, zoom: 2, near: 0.25, far: 40};
  const r3 = extractVisualCameraAndLightParams({camera: camOrtho, scene}, state);
  assert.equal(r3.orthographic, true);
  assert.equal(r3.orthoHalfWidth, 4);
  assert.equal(r3.orthoHalfHeight, 2);
  assert.equal(r3.resetHistory, true);
  assert.ok(r3.fogFar <= 40 && r3.fogNear >= 0.25);

  // Smooth camera motion with projectionMatrix + matrixWorldInverse produces exact prevClipFromCurView; static returns null
  const camMove = {
    isPerspectiveCamera: true,
    fov: 60, zoom: 1, near: 0.1, far: 100,
    projectionMatrix: {elements: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, -1, -1, 0, 0, -0.2, 0]},
    matrixWorld: {elements: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]},
    matrixWorldInverse: {elements: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]},
  };
  const mState = {initialized: false};
  const m0 = extractVisualCameraAndLightParams({camera: camMove}, mState);
  assert.equal(m0.prevClipFromCurView, null, 'first frame resets history and has no prevClipFromCurView');
  const mStatic = extractVisualCameraAndLightParams({camera: camMove}, mState);
  assert.equal(mStatic.prevClipFromCurView, null, 'static camera skips cameraVelocity pass');
  camMove.matrixWorld.elements[12] = 0.5;
  camMove.matrixWorldInverse.elements[12] = -0.5;
  const mPan = extractVisualCameraAndLightParams({camera: camMove}, mState);
  assert.equal(mPan.resetHistory, false);
  assert.ok(mPan.prevClipFromCurView instanceof Float32Array && mPan.prevClipFromCurView.length === 16);
  assert.ok(Math.abs(mPan.prevClipFromCurView[12] - 0.5) < 1e-6);

  // Asymmetric orthographic camera extracts exact projScaleX/Y and projOffsetX/Y without mutating projectionMatrix
  const asymOrtho = {
    isOrthographicCamera: true,
    left: 0, right: 10, top: 10, bottom: 0, zoom: 1, near: 0.1, far: 100,
    projectionMatrix: {elements: [0.2, 0, 0, 0, 0, 0.2, 0, 0, 0, 0, -0.01, 0, -1, -1, 0, 1]},
    // Rotated +90 deg around Y with NO DirectionalLight in scene -> default sunDirection rotates into view space!
    matrixWorldInverse: {elements: [0, 0, 1, 0, 0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 0, 1]},
  };
  const rAsym = extractVisualCameraAndLightParams({camera: asymOrtho}, {initialized: false});
  assert.ok(Math.abs(rAsym.projScaleX - 5.0) < 1e-6);
  assert.ok(Math.abs(rAsym.projOffsetX - 5.0) < 1e-6);
  assert.ok(Math.abs(rAsym.projOffsetY - 5.0) < 1e-6);
  // Default world sunDirection (0, 0.55, -0.835) rotated by +90 deg Y inverse -> vx = -0.835 * (-1) = +0.835!
  assert.ok(rAsym.lightViewDir[0] > 0.8 && Math.abs(rAsym.lightViewDir[2]) < 1e-5, `expected default sun rotated into view space, got ${JSON.stringify(rAsym.lightViewDir)}`);

  // Matrix-only OrthographicCamera (no left/right/top/bottom props) extracts orthoHalfWidth/Height from projectionMatrix!
  const matOnlyOrtho = {
    projectionMatrix: {elements: [0.25, 0, 0, 0, 0, 0.5, 0, 0, 0, 0, -0.02, 0, 0, 0, 0, 1]},
  };
  const rMatOrtho = extractVisualCameraAndLightParams({camera: matOnlyOrtho}, {initialized: false});
  assert.equal(rMatOrtho.orthographic, true);
  assert.ok(Math.abs(rMatOrtho.orthoHalfWidth - 4.0) < 1e-6);
  assert.ok(Math.abs(rMatOrtho.orthoHalfHeight - 2.0) < 1e-6);

  // packXeGtaoUniforms honors explicit tanHalfFovX/tanHalfFovY override when camera aspect differs from canvas
  const uGtao = new Float32Array(packXeGtaoUniforms({width: 64, height: 64, tanHalfFovX: 1.75, tanHalfFovY: 0.75}));
  assert.ok(Math.abs(uGtao[4] - 1.75) < 1e-6);
  assert.ok(Math.abs(uGtao[5] - 0.75) < 1e-6);
});

test('parity visual pipeline estimateBufferBytes returns 0 cleanly without ReferenceError', async () => {
  const parity = await createGpuVisualQualityPipeline(null, {visualPreset: 'parity'});
  assert.equal(parity.isParity, true);
  assert.equal(parity.estimateBufferBytes(1920, 1080), 0);
  assert.equal(parity.getStats().bufferBytesAllocated, 0);
  parity.dispose();
});
