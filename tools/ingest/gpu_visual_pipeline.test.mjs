import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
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
        : full.endsWith('.wasm') ? 'application/wasm' : 'application/octet-stream',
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

  const studioDir = path.join(tmp, 'out_studio');
  const studio = await buildApplication(entry, studioDir, {visualPreset: 'studio'});
  assert.equal(studio.visualPreset.allowParityBenchmarkClaim, false);
  for (const module of ['gpu_atmosphere_froxel', 'gpu_visual_pipeline', 'animation_postprocess']) {
    assert.equal(studio.emittedFiles.includes(`f3d_visual/${module}.mjs`), false);
  }
  // Resolve every static dependency from the emitted package itself.
  assert.ok(studio.emittedFiles.includes('f3d_visual/gpu_texture_visual_pipeline.mjs'));
  for (const file of studio.emittedFiles.filter(file => file.startsWith('f3d_visual/'))) {
    await import(path.join(studioDir, file));
  }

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
  for (const [visualPreset, skyBackdrop, visualWasm, expected] of [
    ['studio', false, true, true], ['studio', false, false, false],
    ['cinematic', true, true, true], ['parity', false, true, false],
  ]) {
    const facade = rendererRoutePlugin({targets: [{url: 'file:///three.module.js', exportName: 'WebGLRenderer'}],
      visualPreset, skyBackdrop, visualWasm}).load('\0f3d-renderer-route:file:///three.module.js');
    assert.equal(facade.includes('loadVisualWasm:'), expected);
  }
});

for (const backend of ['WebGL', 'WebGPU']) for (const visualPreset of ['studio', 'cinematic']) test(`compiled ${backend} app shares the packaged Wasm runtime across concurrent ${visualPreset} renderers`, {
  skip: !process.env.F3D_VISUAL_WASM_DIR && 'Requires the browser + visual-telemetry wasm-bindgen package',
}, async t => {
  const tmp = fs.mkdtempSync(path.join(fs.realpathSync(os.tmpdir()), `f3d-${visualPreset}-app-`));
  const root = path.resolve('upstream/three.js'), out = path.join(tmp, 'out'), entry = path.join(tmp, 'main.mjs');
  const webgl = backend === 'WebGL';
  const three = path.relative(tmp, path.join(root, webgl ? 'build/three.module.js' : 'build/three.webgpu.js')).split(path.sep).join('/');
  fs.writeFileSync(entry, `import * as T from ${JSON.stringify(three)};
    export async function start(warm, checkProbes = null, pixelLights = 0, distant = false, spotCase = null) {
      const renderer = new T.${backend}Renderer();
      try {
        ${webgl ? '' : 'await renderer.init();'}
        renderer.setSize(64, 64, false);
        const scene = new T.Scene(), camera = new T.PerspectiveCamera(55, 1, .1, 100);
        scene.add(new T.Mesh(new T.BoxGeometry(), new T.MeshStandardMaterial()));
        camera.position.z = 3;
        if (spotCase === 'fragCoord') {
          renderer.setSize(64, 48, false);
          renderer.setViewport(0, 8, 64, 32);
          const quad = scene.children[0];
          quad.geometry = new T.PlaneGeometry(2, 2);
          quad.material = new T.ShaderMaterial({
            vertexShader: 'void main() { gl_Position = vec4(position.xy, 0.0, 1.0); }',
            fragmentShader: 'void main() { gl_FragColor = gl_FragCoord.y > 24.0 ? vec4(1.,0.,0.,1.) : vec4(0.,0.,1.,1.); }',
          });
          renderer.render(scene, camera);
          await renderer.waitForGPU();
          return;
        }
        if (spotCase === 'contact') {
          const point = new T.PointLight(0xff8800, 3), spot = new T.SpotLight(0x0088ff, 4);
          const hidden = new T.DirectionalLight();
          hidden.layers.set(1);
          point.position.set(1, 2, 2);
          spot.position.set(-1, 0, 2.5);
          const ambient = new T.AmbientLight();
          scene.add(point, spot, hidden, ambient);
          for (const [x, p, s] of [[0, true, false], [.5, false, true], [.5, true, true]]) {
            camera.position.x = x;
            point.visible = p;
            spot.visible = s;
            renderer.render(scene, camera);
            await renderer.waitForGPU();
          }
          // One face, two finite ranges. The outer samples each receive
          // one lamp and the middle sample receives both. Repeat with the
          // spot last in the clustered packet, behind 62 unreachable lamps.
          camera.position.x = 0;
          point.position.set(-.5, 0, .5625);
          spot.position.set(.5, 0, .5625);
          // Thin raised strips between each outer sample and its lamp.
          // The rays must travel in opposite screen directions. Leave at
          // least one full projected pixel beyond the center ray's 0.35
          // length, including the temporal jitter of the 64x64 viewport.
          for (const x of [-.45, .45]) {
            const rib = new T.Mesh(new T.BoxGeometry(.06, .6, .064), new T.MeshStandardMaterial());
            rib.position.set(x, 0, .532);
            scene.add(rib);
          }
          scene.remove(ambient);
          for (const n of [2, 64]) {
            let lastPad;
            if (n === 64) {
              scene.remove(spot);
              for (let i = 0; i < 62; i++) {
                const pad = new T.PointLight(0xffffff, 3, 1);
                pad.position.set(100, 0, 1);
                scene.add(pad);
                lastPad = pad;
              }
              scene.add(spot);
            }
            for (const range of [.65, 2]) {
              // At long range both sources reach both outer samples. Only
              // the near lamp's ray intersects a strip within contact length.
              point.distance = spot.distance = range;
              renderer.render(scene, camera);
              await renderer.waitForGPU();
              await checkProbes(n, range);
            }
            if (n === 2) {
              hidden.layers.set(0);
              hidden.position.set(0, 0, 2);
              hidden.intensity = 100;
              renderer.render(scene, camera);
              await renderer.waitForGPU();
              await checkProbes(3, 'overlap');
              // A fourth contributor still needs the strongest + residual
              // route. It must invalidate the three-way split on this pixel.
              const fill = new T.DirectionalLight(0xffffff, .01);
              fill.position.set(0, 0, 2);
              scene.add(fill);
              for (const intensity of [.1, 100]) {
                hidden.intensity = intensity;
                renderer.render(scene, camera);
                await renderer.waitForGPU();
                await checkProbes(4, intensity === 100 ? 'brightSun' : 'faintSun');
              }
              scene.remove(fill);
              hidden.layers.set(1);
            } else {
              // Replace the last unreachable lamp with a green sun. At
              // the right strip only slot 63 is blocked, so equal first
              // and second visibilities must not take the scalar shortcut.
              scene.remove(hidden, lastPad, spot);
              hidden.layers.set(0);
              hidden.color.setHex(0x00ff00);
              scene.add(hidden, spot);
              renderer.render(scene, camera);
              await renderer.waitForGPU();
              await checkProbes(64, 'overlap');
            }
          }
          scene.clear();
          hidden.layers.set(0);
          hidden.position.set(0, 0, 2);
          scene.add(new T.Mesh(new T.BoxGeometry(), new T.MeshStandardMaterial()), hidden);
          renderer.render(scene, camera);
          await renderer.waitForGPU();
          return;
        }
        if (spotCase === 'glass') {
          const panel = scene.children[0], calls = [];
          panel.material.emissive.setHex(0xffffff);
          panel.material.emissiveIntensity = 3;
          panel.scale.set(.42, 1.45, .05);
          const material = new T.MeshPhysicalMaterial({transmission: 1, thickness: .35,
            ior: 1.5, dispersion: .4, attenuationDistance: .4});
          const glass = new T.Mesh(new T.BoxGeometry(2.25, 2.25, .08), material);
          glass.position.z = .5;
          scene.add(glass, new T.AmbientLight(0xffffff, .25));
          panel.onBeforeRender = () => calls.push('panel');
          glass.onBeforeRender = () => calls.push('glass');
          for (const [x, tint, rough] of [[-.5, 0xffffff, .12], [.5, 0xffffff, .12],
              [.5, 0xff4422, .12], [.5, 0xffffff, .75]]) {
            panel.position.x = x;
            material.attenuationColor.setHex(tint);
            material.roughness = rough;
            renderer.render(scene, camera);
            await renderer.waitForGPU();
            const d = renderer.info.f3d.sessionDiagnostics.renderer;
            checkProbes(calls.splice(0), d.transparentPostPassDispatched);
          }
          // Two opaque draws require exactly one observable comparison,
          // even with a transmission prepass and a post-composite glass draw.
          const other = new T.Mesh(panel.geometry, panel.material);
          other.position.y = -1;
          scene.add(other);
          renderer.setOpaqueSort((a, b) => { calls.push('sort'); return a.id - b.id; });
          renderer.render(scene, camera);
          await renderer.waitForGPU();
          checkProbes(calls, renderer.info.f3d.sessionDiagnostics.renderer.transparentPostPassDispatched);
          return;
        }
        if (distant) {
          camera.far = 200;
          camera.position.z = 120;
          camera.zoom = 40;
          camera.updateProjectionMatrix();
        }
        if (spotCase) {
          const corridor = spotCase.startsWith('corridor');
          if (corridor) {
            // 29 bounded aisle lights plus the three spots below. The aisle
            // lights reach the floor and side walls but not the center sample.
            const paint = new T.MeshStandardMaterial({color: 0xaaaaaa});
            const floor = new T.Mesh(new T.BoxGeometry(3.6, .1, 15), paint);
            floor.position.set(0, -.75, -6.5);
            scene.add(floor);
            for (const x of [-1.8, 1.8]) {
              const side = new T.Mesh(new T.BoxGeometry(.1, 2, 15), paint);
              side.position.set(x, .25, -6.5);
              scene.add(side);
            }
            for (let i = 0; i < 29; i++) {
              const aisle = new T.PointLight(0xffd080, spotCase === 'corridorQuiet' ? 0 : 4, 1.15);
              aisle.position.set(i % 2 ? -1.35 : 1.35, 0, .25 - Math.floor(i / 2) * .9);
              scene.add(aisle);
            }
          }
          // Only the last, blue lamp is behind this wall as seen from the
          // receiver. Neither wall position covers the camera's center ray.
          const wall = new T.Mesh(new T.BoxGeometry(.65, .65, .18), new T.MeshStandardMaterial());
          wall.position.set(spotCase === 'clear' || spotCase === 'corridorClear' ? 4 : 1, 0, 1.5);
          scene.add(wall);
          const masked = new T.SpotLight(0xffffff, 100);
          masked.layers.set(1);
          const hiddenSun = new T.DirectionalLight(0xffffff, 100);
          hiddenSun.layers.set(1);
          if (spotCase !== 'uniform') scene.add(masked, hiddenSun);
          const padding = corridor || spotCase === 'uniform' ? 0 : spotCase === 'limit' || spotCase === 'crowded' ? 61 : 7;
          for (let i = 0; i < padding; i++) {
            // These lamps outrank the three local spots by intensity alone,
            // but cannot illuminate the wall or the receiver.
            const distant = spotCase === 'crowded' ? new T.SpotLight(0xffffff, 100, 2) : new T.PointLight(0xffffff, 1, 2);
            distant.position.x = 100;
            scene.add(distant);
          }
          const primary = new T.SpotLight(0x00ff00, 12, 7);
          const second = new T.SpotLight(0xff0000, 6, 7);
          const blue = new T.SpotLight(0x0000ff, spotCase === 'dark' || spotCase === 'corridorDark' ? 0 : 14, 7);
          primary.position.set(-2, 0, 2.5);
          second.position.set(0, 2, 2.5);
          blue.position.set(2, 0, 2.5);
          scene.add(primary, second, blue);
          const draw = async () => {
            renderer.render(scene, camera);
            await renderer.waitForGPU();
            if (checkProbes) checkProbes();
          };
          await draw();
          if (spotCase === 'cache') {
            // WebGL hands off from captured geometry to a new live upload.
            // Check reuse on the next unchanged frame after that transition.
            await draw();
            await draw();
            blue.position.x += .25;
            await draw();
            blue.visible = false;
            await draw();
            wall.position.y = .05;
            await draw();
            wall.position.y = .1;
            await draw();
            wall.visible = false;
            await draw();
            blue.visible = true;
            await draw();
            blue.intensity = 30;
            await draw();
            blue.intensity = 200; // Becomes primary without changing a projection.
            await draw();
            second.visible = blue.visible = false;
            await draw();
            second.visible = blue.visible = true;
            await draw();
            await draw(); // Same post-prepare geometry handoff as the first frame.
            const visitor = new T.SpotLight(0xffffff, 100, 7);
            visitor.position.set(100, 0, 2.5);
            scene.add(visitor);
            await draw();
            visitor.position.x = .25;
            await draw();
            await draw();
            visitor.position.x = 100;
            await draw();
            // Move the allocation owner to the end of the light packet.
            // Every descriptor index changes, but the cached texels do not.
            scene.remove(primary);
            scene.add(primary);
            await draw();
          }
          if (blue.shadow.map || blue.castShadow || wall.castShadow || wall.receiveShadow)
            throw new Error('Staging mutated source shadow state');
          return;
        }
        if (pixelLights) {
          // The same unlimited point and last-slot spot contribute in all
          // three frames. Distant lamps miss the sparse cell, dark lamps
          // overlap the dense one and fill both mask words before the spot.
          const fill = new T.PointLight(0x2040ff, 2);
          fill.position.set(-.5, 0, 2);
          scene.add(fill);
          for (let i = 2; i < pixelLights; i++) {
            const pad = new T.PointLight(0xffffff, pixelLights === 64 ? 0 : 2, 4);
            pad.position.set(pixelLights === 64 ? 0 : 100, 0, 1);
            scene.add(pad);
          }
          const spot = new T.SpotLight(0xff2010, pixelLights === -1 ? 0 : 6, 4);
          spot.position.set(.3, 0, 2);
          scene.add(spot);
        }
        renderer.render(scene, camera);
        await renderer.waitForGPU();
        if (checkProbes) {
          const extra = new T.Mesh(scene.children[0].geometry, scene.children[0].material);
          extra.position.x = .9;
          scene.add(extra);
          renderer.render(scene, camera);
          await renderer.waitForGPU();
          const gi = renderer.info.f3d.visualPreset.gi;
          if (!gi || gi.state === 'inactive' || !gi.capturedProbes) throw new Error('Missing two-mesh probe capture');
          scene.remove(extra);
          renderer.render(scene, camera);
          await renderer.waitForGPU();
          if (renderer.info.f3d.visualPreset.gi.state !== 'inactive')
            throw new Error('The single remaining mesh inherited lighting from another draw list');
          const lights = Array.from({length: 64}, (_, i) => {
            const lamp = new T.PointLight(0xffffff, .04, i === 0 ? 0 : 4);
            lamp.position.set(i < 8 ? 100 : 0, 0, 2);
            return lamp;
          });
          scene.add(...lights);
          for (const n of [8, 9, 64, 9, 8]) {
            for (let i = 0; i < lights.length; i++) lights[i].visible = i < n;
            camera.position.x += .1;
            renderer.render(scene, camera);
            await renderer.waitForGPU();
            checkProbes(n);
          }
        }
        if (warm) {
          // Cinematic bakes one environment face per frame. A static sky must
          // finish the first cube before measuring both stable history phases.
          for (let i = 0; i < 6 && renderer.info.f3d.autoIbl?.faceAmortizationInFlight; i++) {
            renderer.render(scene, camera);
            await renderer.waitForGPU();
          }
          if (renderer.info.f3d.autoIbl?.faceAmortizationInFlight) throw new Error('Static sky failed to settle');
          // Idle refinement freezes exposure. Warm both exposure slots in
          // motion before the static interval, then measure the return to motion.
          for (const x of [-.125, 0, 0, 0]) {
            scene.children[0].position.x = x;
            renderer.render(scene, camera);
            await renderer.waitForGPU();
          }
          for (const x of [.25, .5]) {
            scene.children[0].position.x = x;
            warm();
            renderer.render(scene, camera);
            await renderer.waitForGPU();
          }
          // A blended draw consumes the opaque composite before temporal resolve.
          const glass = new T.Mesh(scene.children[0].geometry,
            new T.MeshStandardMaterial({transparent: true, opacity: .5}));
          glass.position.z = .5;
          scene.add(glass);
          warm();
          renderer.render(scene, camera);
          await renderer.waitForGPU();
          if (!renderer.info.f3d.sessionDiagnostics.renderer.transparentPostPassDispatched)
            throw new Error('Transparent draw skipped the composite boundary');
          for (const x of [-.25, .1]) {
            glass.position.x = x;
            warm();
            renderer.render(scene, camera);
            await renderer.waitForGPU();
          }
        }
        const d = renderer.info.f3d;
        return [${webgl ? 'd.visualPreset.webglVqRoute' : 'd.sessionDiagnostics.renderer.mrtMode.startsWith("mrt-v15-")'}, !!d.visualTimings, d.sessionDiagnostics.renderer.sharedSsgiReflection];
      } finally { renderer.dispose(); }
    }`, {flag: 'wx'});
  const result = await buildApplication(entry, out, {packageRootUrl: pathToFileURL(root + path.sep).href,
    visualPreset, skyBackdrop: visualPreset === 'cinematic', routeWebGLRenderer: webgl, routeWebGPURenderer: !webgl,
    specializeRustCore: true, requireRustWasm: true,
    rustWasmPkgDir: process.env.F3D_VISUAL_WASM_DIR});
  assert.equal(result.rendererRoute.routed, true, JSON.stringify(result.rendererRoute));
  const server = await serveDirCors(out);
  let browser;
  try {
    browser = await launchChromeWebGpuSession();
    const run = await browser.runGpuScript(`async ({device}, url) => {
      const app = await import(url), stream = WebAssembly.instantiateStreaming;
      let count = 0;
      WebAssembly.instantiateStreaming = (...args) => { count++; return stream(...args); };
      try {
        const begin = GPUCommandEncoder.prototype.beginComputePass;
        const allocate = GPUDevice.prototype.createBuffer;
        const stages = [], grids = [];
        let allocations = 0, routes;
        try {
          GPUDevice.prototype.createBuffer = function (desc) {
            if (desc.label?.startsWith('f3d-cluster-')) allocations++;
            return allocate.call(this, desc);
          };
          GPUCommandEncoder.prototype.beginComputePass = function (desc) {
            if (desc?.label?.startsWith('f3d-cluster-')) stages.push(desc.label);
            return begin.call(this, desc);
          };
          routes = await Promise.all([app.start(null, n => {
            grids.push([n, allocations, stages.splice(0)]);
            allocations = 0;
          }), app.start()]);
        } finally {
          GPUCommandEncoder.prototype.beginComputePass = begin;
          GPUDevice.prototype.createBuffer = allocate;
        }
        const submit = GPUQueue.prototype.submit, createGroup = GPUDevice.prototype.createBindGroup;
        const createEncoder = GPUDevice.prototype.createCommandEncoder;
        const acquire = GPUCanvasContext.prototype.getCurrentTexture, view = GPUTexture.prototype.createView;
        const presentations = new WeakSet();
        const frames = [], samples = {}, glass = [];
        try {
          let canvas, image, pixels, presenting = true;
          GPUCanvasContext.prototype.getCurrentTexture = function () {
            canvas = this.canvas;
            return acquire.call(this);
          };
          GPUQueue.prototype.submit = function (commands) {
            submit.call(this, commands);
            if (!canvas || !presenting) return;
            const ctx = new OffscreenCanvas(64, 64).getContext('2d');
            ctx.drawImage(canvas, 0, 0);
            image = ctx.getImageData(0, 0, 64, 64).data;
            canvas = null;
          };
          if (${webgl}) {
            await app.start(null, null, 0, false, 'fragCoord');
            const top = (20 * 64 + 32) * 4, bottom = (28 * 64 + 32) * 4;
            if (!image || image[top] <= image[top + 2] || image[bottom + 2] <= image[bottom])
              throw new Error('gl_FragCoord must use the resized drawing buffer and bottom-left origin');
          }
          for (const distant of [false, true]) for (const n of (distant ? [8, 9, -1] : [8, 9, 64, -1])) {
            image = null;
            await app.start(null, null, n, distant);
            if (!image) throw new Error('No presented frame for ' + n + ' lights');
            if (n === 8) pixels = image;
            const differences = image.reduce((sum, v, i) => sum + Number(v !== pixels[i]), 0);
            if (n === -1 ? differences === 0 : differences !== 0)
              throw new Error(n + ' lights changed ' + differences + ' channels relative to the uniform loop');
          }
          const floorRed = {};
          for (const kind of ['clear', 'blocked', 'dark', 'uniform', 'limit', 'crowded',
            'corridorClear', 'corridor', 'corridorDark', 'corridorQuiet']) {
            image = null;
            await app.start(null, null, 0, false, kind);
            const rgb = [0, 0, 0];
            for (let y = 30; y < 34; y++) for (let x = 30; x < 34; x++)
              for (let c = 0; c < 3; c++) rgb[c] += image[(y * 64 + x) * 4 + c] / 16;
            samples[kind] = rgb;
            if (kind === 'corridor' || kind === 'corridorQuiet') {
              floorRed[kind] = 0;
              for (let y = 46; y < 50; y++) for (let x = 54; x < 58; x++)
                floorRed[kind] += image[(y * 64 + x) * 4] / 16;
            }
          }
          // A lit primary must remain visible while the wall brings the
          // blocked blue channel within one 8-bit level of switching it off.
          if (!(samples.clear[2] > samples.blocked[2] + 5 && samples.blocked[1] > 30 &&
            Math.abs(samples.blocked[2] - samples.dark[2]) <= 1 &&
            samples.uniform.every((v, i) => v === samples.blocked[i] && v === samples.limit[i] && v === samples.crowded[i])))
            throw new Error('Third spotlight occlusion: ' + JSON.stringify(samples));
          if (!(floorRed.corridor > floorRed.corridorQuiet + 5 && samples.corridor[1] > 30 &&
            samples.corridorClear[2] > samples.corridor[2] + 5 &&
            Math.abs(samples.corridor[2] - samples.corridorDark[2]) <= 1))
            throw new Error('32-light corridor ' + JSON.stringify({floorRed, samples}));
          const copy = GPUCommandEncoder.prototype.copyTextureToTexture;
          const beginGlassPass = GPUCommandEncoder.prototype.beginRenderPass;
          const sources = [];
          try {
            // Reading the canvas after an intermediate submit invalidates
            // the acquired presentation texture in Safari.
            presenting = false;
            GPUCommandEncoder.prototype.beginRenderPass = function (desc) {
              if (desc.label === 'Animation output') presenting = true;
              return beginGlassPass.call(this, desc);
            };
            image = null;
            GPUCommandEncoder.prototype.copyTextureToTexture = function (src, dst, size) {
              if (dst.texture.label.startsWith('f3d-framebuffer-texture')) sources.push(src.texture.label);
              return copy.call(this, src, dst, size);
            };
            await app.start(null, (calls, split) => {
              if (!image) throw new Error('Missing glass presentation');
              const sample = x => {
                const rgb = [0, 0, 0];
                for (let y = 30; y < 34; y++) for (let i = x - 2; i < x + 2; i++)
                  for (let c = 0; c < 3; c++) rgb[c] += image[(y * 64 + i) * 4 + c] / 16;
                return rgb;
              };
              glass.push({calls, split, sources: sources.splice(0), left: sample(22), right: sample(42)});
              image = canvas = null;
              presenting = false;
            }, 0, false, 'glass');
          } finally {
            GPUCommandEncoder.prototype.copyTextureToTexture = copy;
            GPUCommandEncoder.prototype.beginRenderPass = beginGlassPass;
            presenting = true;
          }
          GPUQueue.prototype.submit = submit;
          const write = GPUQueue.prototype.writeBuffer, endpoints = [];
          const makeTexture = GPUDevice.prototype.createTexture, beginContact = GPUCommandEncoder.prototype.beginRenderPass;
          const owners = [], visibility = [], flagViews = new WeakMap();
          let flags, contactDevice, contacts;
          try {
            GPUDevice.prototype.createTexture = function (desc) {
              const texture = makeTexture.call(this, desc);
              if (desc.label === 'f3d-tv-contact') {
                contacts = texture;
                contactDevice = this;
              }
              return texture;
            };
            GPUTexture.prototype.createView = function (desc) {
              const result = view.call(this, desc);
              if (this.format === 'rg8unorm' || this.format === 'rg16float') flagViews.set(result, this);
              return result;
            };
            GPUCommandEncoder.prototype.beginRenderPass = function (desc) {
              const target = flagViews.get(desc.colorAttachments[4]?.view);
              if (target) flags = target;
              return beginContact.call(this, desc);
            };
            GPUQueue.prototype.writeBuffer = function (buffer, offset, data, ...rest) {
              if (buffer.label === 'f3d-tv-u-contact') {
                const mode = new Uint32Array(data)[12];
                if (mode & 8) {
                  const count = new Uint32Array(data)[14];
                  endpoints.push([...new Float32Array(data, 80, 4), ...new Float32Array(data, 80 + 16*(count - 1), 4)]);
                } else endpoints.push([...new Float32Array(data, 32, 3), (mode & 4) ? 1 : 0]);
              }
              return write.call(this, buffer, offset, data, ...rest);
            };
            await app.start(null, async (n, lighting) => {
              const read = contactDevice.createBuffer({size: 512, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ});
              const enc = contactDevice.createCommandEncoder();
              enc.copyTextureToBuffer({texture: flags, origin: [0, 32]}, {buffer: read}, [64, 1]);
              enc.copyTextureToBuffer({texture: contacts, origin: [0, 32]}, {buffer: read, offset: 256}, [64, 1]);
              contactDevice.queue.submit([enc.finish()]);
              await read.mapAsync(GPUMapMode.READ);
              const data = read.getMappedRange();
              const cs = new Float32Array(data, 256);
              const row = new Uint16Array(data, 0, 128);
              const sourceSlots = x => (row[2*x] & 0x7fff) - 0x3c00;
              if (lighting === 'overlap') {
                // A bright sun has an unobstructed ray. It must not erase
                // the point and spot contacts on opposite sides of the face.
                for (const x of [25, 38]) {
                  if (n === 64) {
                    const first = row[2*x+1] - 0xbc00, both = sourceSlots(x);
                    if ((first & 0xf0f) !== 15 || (both & 0x1f0f) !== 0x100f)
                      throw new Error('Point must own red and spot must own blue ' + JSON.stringify({first,both}));
                  }
                  const steps = -cs[x] - 1;
                  const point = steps & 31, second = (steps >> 5) & 31, third = (steps >> 10) & 31;
                  const [spot, sun] = n === 64 ? [third, second] : [second, third];
                  if (!(steps >= 0 && (x === 25 ? point < 16 && spot === 16 : point === 16 && spot < 16)
                    && sun === 16 && cs[32] === 1))
                    throw new Error('Three-light contact lost at ' + x + ' ' + JSON.stringify([cs[25],cs[32],cs[38]]));
                }
              } else if (n === 4) {
                // A faint sun leaves each nearby lamp dominant. A bright
                // sun wins on both sides and has a clear ray toward +Z.
                const slots = [25,38].map(sourceSlots);
                const residual = id => id | (id << 6);
                const ok = lighting === 'brightSun'
                  ? slots.every(id => id === residual(2)) && cs[25] === 1 && cs[38] === 1
                  : slots[0] === residual(0) && slots[1] === residual(1) && [25,38].every(x => {
                      const steps = -cs[x] - 1;
                      return (steps & 31) < 16 && (steps >> 5) === 16;
                    });
                if (!ok) throw new Error('Unexpected primary or residual ' + JSON.stringify({lighting,slots,cs:[cs[25],cs[38]]}));
              } else if (lighting === 2) {
                // Decode the two 5-bit step counts independently. Treating
                // the sum as one light would also shadow the unblocked side.
                const left = -cs[25] - 1, right = -cs[38] - 1;
                if (!(left >= 0 && (left & 31) < 16 && (left >> 5) === 16 &&
                  (right & 31) === 16 && (right >> 5) < 16 && cs[32] === 1))
                  throw new Error('Unexpected paired visibility at ' + n + ' lights ' + JSON.stringify([left,right]));
                for (const x of [25, 32, 38]) {
                  const slots = sourceSlots(x);
                  const weights = row[2*x+1] - 0xbc00;
                  if (slots !== (n-1)*64 || (weights & 0xf0f) !== 15 || !(weights & 0x2000))
                    throw new Error('Unexpected paired slots or RGB shares ' + JSON.stringify({x,slots,weights}));
                }
                const green = (row[65] >> 4) & 15;
                if (green === 0 || green === 15) throw new Error('Missing shared green channel');
              } else {
                const values = new Float16Array(data);
                owners.push([n, ...[25, 38].map(x => Math.round(values[2*x] * 255) & 127)]);
                visibility.push([cs[25], cs[32], cs[38]]);
              }
              read.unmap();
              read.destroy();
            }, 0, false, 'contact');
          } finally {
            GPUQueue.prototype.writeBuffer = write;
            GPUDevice.prototype.createTexture = makeTexture;
            GPUTexture.prototype.createView = view;
            GPUCommandEncoder.prototype.beginRenderPass = beginContact;
          }
          if (JSON.stringify(owners) !== JSON.stringify([[2, 1, 2], [64, 1, 64]]))
            throw new Error('Unexpected per-pixel contact owners ' + JSON.stringify(owners));
          if (!visibility.every(([left, center, right]) => left < 1 && center === 1 && right < 1))
            throw new Error('Missing contact under raised strips ' + JSON.stringify(visibility));
          const pair = [-.5, 0, -2.4375, 1, .5, 0, -2.4375, 1];
          const triple = [-.5, 0, -2.4375, 1, 0, 0, 1, 0];
          if (JSON.stringify(endpoints) !== JSON.stringify([[1, 2, -1, 1], [-1.5, 0, -.5, 1],
            [.5, 2, -1, 1, -1.5, 0, -.5, 1], pair, pair, triple, triple, triple,
            pair, pair, pair, [0, 0, 1, 0]]))
            throw new Error('Unexpected view-space contact lights ' + JSON.stringify(endpoints));
          const beginRender = GPUCommandEncoder.prototype.beginRenderPass;
          const layerViews = new WeakMap(), depthPasses = [], shadowFrames = [];
          try {
            GPUTexture.prototype.createView = function (desc) {
              const result = view.call(this, desc);
              if (this.label.startsWith('f3d-three-shadow') && desc?.dimension === '2d' && this.depthOrArrayLayers === 3)
                layerViews.set(result, (this.label.endsWith('/working') ? 'moving' : 'static') + desc.baseArrayLayer);
              return result;
            };
            GPUCommandEncoder.prototype.beginRenderPass = function (desc) {
              const layer = layerViews.get(desc.depthStencilAttachment?.view);
              if (layer) depthPasses.push(layer);
              return beginRender.call(this, desc);
            };
            await app.start(null, () => shadowFrames.push(depthPasses.splice(0)), 0, false, 'cache');
          } finally {
            GPUCommandEncoder.prototype.beginRenderPass = beginRender;
            GPUTexture.prototype.createView = view;
          }
          if (JSON.stringify(shadowFrames) !== JSON.stringify([
            ['static0', 'static1', 'static2'], ${webgl ? "['static0', 'static1', 'static2']" : "[]"}, [], ['static2'], ['static2'],
            ['static0', 'static1', 'moving0', 'moving1'], ['moving0', 'moving1'], [],
            ['static2'], [], [], [], ['static0', 'static1', 'static2'],
            ${webgl ? "['static0', 'static1', 'static2']" : "[]"},
            [], ['static2'], [], ['static2'], [],
          ])) throw new Error('Unexpected spot shadow refreshes ' + JSON.stringify(shadowFrames));
          GPUCanvasContext.prototype.getCurrentTexture = function () {
            const texture = acquire.call(this);
            presentations.add(texture);
            return texture;
          };
          await app.start(() => {
            const frame = {encoders: 0, submits: 0, groups: 0, intermediateViews: 0, canvasViews: 0};
            frames.push(frame);
            GPUDevice.prototype.createCommandEncoder = function (desc) { frame.encoders++; return createEncoder.call(this, desc); };
            GPUQueue.prototype.submit = function (commands) { frame.submits++; return submit.call(this, commands); };
            GPUDevice.prototype.createBindGroup = function (desc) { frame.groups++; return createGroup.call(this, desc); };
            GPUTexture.prototype.createView = function (desc) {
              if (presentations.has(this)) frame.canvasViews++;
              else frame.intermediateViews++;
              return view.call(this, desc);
            };
          });
        } finally {
          GPUTexture.prototype.createView = view;
          GPUCanvasContext.prototype.getCurrentTexture = acquire;
          GPUQueue.prototype.submit = submit;
          GPUDevice.prototype.createCommandEncoder = createEncoder;
          GPUDevice.prototype.createBindGroup = createGroup;
        }
        // Use the instance initialized by the routed renderer. The staged
        // wasm-bindgen source is a separate module when Rollup emits a chunk.
        const wasm = await import(new URL(${JSON.stringify(fs.readdirSync(out).find(name =>
          /^f3d_runtime-.*\.js$/.test(name)) ?? './f3d_wasm/f3d_runtime.js')}, url));
        const {createRustCoreWebGpuBridge} = await import(new URL('./f3d_rust_core_bridge.mjs', url));
        const bridge = createRustCoreWebGpuBridge({device, wasm});
        const q = [0, 0, 0, 1], s = [1, 1, 1];
        try {
          const root = bridge.addNode(null, [1, 0, 0], q, s);
          bridge.addNode(root, [10, 0, 0], q, s);
          const motion = [];
          for (const [x, action] of [[1, 'main'], [2, 'offscreen'], [3, 'cancel'], [4, 'main'], [4, 'main']]) {
            bridge.beginFrame();
            bridge.setTrs(root, [x, 0, 0], q, s);
            bridge.flushDirtyTransformsToStaging();
            const {slots, pairs, stride} = bridge.motionAffinePairs();
            const data = new DataView(pairs.buffer, pairs.byteOffset, pairs.byteLength);
            motion.push(Array.from(slots, (slot, i) => [slot, data.getFloat32(i * stride + 12, true),
              data.getFloat32(i * stride + 60, true)]));
            if (action === 'cancel') bridge.cancelFrame();
            else {
              device.queue.submit([]);
              await bridge.finishFrame({presentMotion: action === 'main'}).completionPromise;
            }
          }
          const blended = frames.splice(-2);
          return {routes, count, motion, grids, split: frames.pop().submits > 1, frames, blended, samples, glass};
        } finally { bridge.dispose(); }
      } finally { WebAssembly.instantiateStreaming = stream; }
    }`, server.baseUrl + '/main.js');
    assert.equal(run.ok, true, run.thrown);
    assert.deepEqual(run.gpuErrors, []);
    const stages = ['f3d-cluster-build', 'f3d-cluster-assign'];
    const {samples, glass, ...telemetry} = run.result;
    assert.equal(glass.length, 5);
    t.diagnostic(`${backend} ${visualPreset} glass ${JSON.stringify(glass)}`);
    for (const [index, frame] of glass.entries()) {
      const calls = webgl ? ['panel', 'panel', 'glass'] : ['panel', 'glass'];
      if (index === 4) calls.unshift('sort');
      assert.equal(frame.split, index !== 4 || !webgl);
      assert.deepEqual(frame.calls, calls);
      if (!webgl) assert.deepEqual(frame.sources, ['f3d-tv-comp-hdr']);
    }
    const [first, moved, tinted, frosted] = glass;
    assert.ok(first.left[0] > first.right[0] + 64 && moved.right[0] > moved.left[0] + 64,
      'the current emitter must appear on the correct side immediately');
    assert.ok(tinted.right[0] > tinted.right[2] + 32, 'glass absorption must follow the live tint');
    assert.ok(frosted.left[0] > moved.left[0] + 32, 'roughness must spread the highlight');
    t.diagnostic(`${backend} ${visualPreset} spotlight center RGB ${JSON.stringify(samples)}`);
    assert.deepEqual(telemetry, {routes: Array(2).fill([webgl ? 'core-mrt' : true, true, true]), count: 1, split: true,
      grids: [[8, 0, []], [9, 4, stages], [64, 0, stages.slice(1)], [9, 0, stages.slice(1)], [8, 0, []]],
      blended: Array(2).fill({encoders: 2, submits: 2, groups: 0, intermediateViews: 0, canvasViews: 1}),
      frames: Array(2).fill({encoders: 1, submits: 1, groups: 0, intermediateViews: 0, canvasViews: 1}),
      motion: [[], [[0, 2, 1], [1, 12, 11]], [[0, 3, 1], [1, 13, 11]], [[0, 4, 1], [1, 14, 11]], []]});
  } finally {
    await browser?.close();
    await server.close();
  }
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

test('createGpuHdrCanvasRenderer wires FULL live Cinematic visual pipeline + current-frame halo + AgX/Dither onto real WebGPU canvas and preserves dither across prepare()', async () => {
  const ingestDir = path.dirname(new URL(import.meta.url).pathname);
  const server = await serveDirCors(ingestDir);
  const session = await launchChromeWebGpuSession();
  try {
    const gpuRes = await session.runGpuScript(
      `async ({ device }, p) => {
        const { createGpuHdrCanvasRenderer } = await import(p.baseUrl + '/gpu_hdr_canvas.mjs');
        const { createGpuTextureVisualPipeline } = await import(p.baseUrl + '/gpu_texture_visual_pipeline.mjs');

        device.pushErrorScope('out-of-memory');
        device.pushErrorScope('validation');

        const makeSceneFactory = (dev, forwardMrt = false) => {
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
              forwardMrt,
              render(_input, frame, _source, _depth, _jitter, phase, temporal) {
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
                if (forwardMrt && phase === 'opaque') temporal.continueScene(enc);
                else d.queue.submit([enc.finish()]);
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

        const cinematicOptions = {
          device,
          visualPreset: 'cinematic',
          reversedDepthBuffer: false,
          renderTarget: { format: 'rgba16float', depthFormat: 'depth32float', sampleCount: 1 },
          target: { width: 32, height: 32 },
        };
        // Keep the reference on the independent, full-size HDR target used by
        // borrowed visual pipelines without frame-local scratch support.
        const independent = await createGpuTextureVisualPipeline(device, {
          visualPreset: 'cinematic', sampleCount: 1, outputFormat: 'rgba16float', enableAutoExposure: false,
        });
        const cinCanvas = await createGpuHdrCanvasRenderer(canvas, makeSceneFactory(device), {
          ...cinematicOptions, visualPipeline: Object.create(independent, {canReuseHdrComposite: {value: false}}),
        });
        const other = document.createElement('canvas');
        const joined = await createGpuHdrCanvasRenderer(other, makeSceneFactory(device, true), cinematicOptions);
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
        const submit = device.queue.submit.bind(device.queue);
        const createGroup = device.createBindGroup.bind(device);
        let submits = 0, groups = 0;
        device.queue.submit = commands => { submits++; return submit(commands); };
        device.createBindGroup = descriptor => { groups++; return createGroup(descriptor); };
        // Warm both history phases after the reset frame.
        const allocateTexture = device.createTexture.bind(device);
        let reflectionScratch, pyramidCount = 0;
        device.createTexture = desc => {
          const tex = allocateTexture(desc);
          if (desc.label === 'f3d-tv-ssr-half') reflectionScratch = tex;
          if (desc.label === 'f3d-tv-hdr-mips') pyramidCount++;
          return tex;
        };
        cinCanvas.render(mockSceneInput);
        const coldPasses = cinCanvas.diagnostics.renderer.visualPasses;
        for (let i = 1; i < 3; i++) cinCanvas.render(mockSceneInput);
        submits = groups = 0;
        cinCanvas.render(mockSceneInput);
        const splitSubmits = submits, splitGroups = groups;
        device.createTexture = allocateTexture;
        submits = 0;
        // Repeat exactly the same four frames with a shared command encoder.
        // Capture both page images before giving control back to the browser.
        for (let i = 0; i < 4; i++) joined.render(mockSceneInput);
        const joinedSubmits = submits;
        device.queue.submit = submit;
        device.createBindGroup = createGroup;
        const size = 32 * 256;
        const pixels = device.createBuffer({size: 2 * size, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST});
        const copy = device.createCommandEncoder();
        for (const [index, page] of [canvas, other].entries()) {
          copy.copyTextureToBuffer({texture: page.getContext('webgpu').getCurrentTexture()},
            {buffer: pixels, offset: index * size, bytesPerRow: 256}, [32, 32]);
        }
        submit([copy.finish()]);
        await pixels.mapAsync(GPUMapMode.READ);
        const bytes = new Uint8Array(pixels.getMappedRange());
        let differences = 0;
        const colors = new Set();
        for (let row = 0; row < 32; row++) {
          const start = 256 * row;
          for (let i = start; i < start + 128; i++) differences += Number(bytes[i] !== bytes[i + size]);
          for (const rgba of new Uint32Array(bytes.buffer, start, 32)) colors.add(rgba);
        }
        pixels.unmap();
        pixels.destroy();
        await joined.whenIdle();
        joined.dispose();
        await cinCanvas.whenIdle();
        const diag1 = cinCanvas.diagnostics.renderer;

        // Rebuild from three different current images in ONE submission.
        // Read the actual SSR scratch after each use, before the next overwrite.
        const glowPixels = device.createBuffer({size: 3 * 256, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ});
        const glowEncoder = device.createCommandEncoder();
        for (const [frame, brightness] of [20, 20, 0.5].entries()) {
          const source = device.createTexture({size: [32,32], format: 'rgba16float',
            usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST});
          const data = new Float16Array(32 * 32 * 4);
          const left = frame ? 20 : 4;
          for (let y = 12; y < 20; y++) for (let x = left; x < left + 8; x++) {
            data.set([brightness, brightness, brightness, 1], 4 * (y * 32 + x));
          }
          device.queue.writeTexture({texture: source}, data, {bytesPerRow: 256}, [32, 32]);
          independent.encodeCurrentBloom(glowEncoder, source);
          glowEncoder.copyTextureToBuffer({texture: reflectionScratch, origin: [0, 8]},
            {buffer: glowPixels, offset: frame * 256, bytesPerRow: 256}, [16, 1]);
        }
        submit([glowEncoder.finish()]);
        await glowPixels.mapAsync(GPUMapMode.READ);
        const haloData = new Float16Array(glowPixels.getMappedRange());
        const halo = [0, 1, 2].map(frame => [4, 12].map(x => {
          const i = frame * 128 + x * 4;
          return Array.from(haloData.slice(i, i + 3));
        }));
        glowPixels.unmap();
        glowPixels.destroy();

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
        independent.dispose();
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
          splitSubmits, splitGroups, joinedSubmits, differences, colors: colors.size, halo, pyramidCount,
          bentNormal: diag1.bentNormalActive, skippedNormals: diag1.depthNormalsSkipped,
          inlineDepth: diag1.inlineDepth, msaaInlineDepth: msaaTexDiag.inlineDepth,
          coldPasses, visualPasses1: diag1.visualPasses,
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
    assert.equal(r.visualPipelineKindMsaaSky, 'texture-native', 'F3D-VQ2.10 retired the legacy skyBackdrop storage-buffer detour');
    assert.equal(r.autoExposureEnabled, true);
    assert.equal(r.splitSubmits, 2, 'one borrowed scene submission and one HDR post submission');
    assert.equal(r.joinedSubmits, 4, 'one shared submission for each of four frames');
    assert.ok(r.colors > 8, 'the reference readback must contain a nonuniform scene');
    assert.equal(r.differences, 0, 'sharing an encoder must preserve every output byte');
    assert.equal(r.splitGroups, 0, 'stable inputs must reuse all post-process bind groups');
    assert.equal(r.pyramidCount, 1, 'reflections and bloom must share one mip chain');
    const [[lit, right], [left, moved], [dark, dim]] = r.halo;
    assert.ok(lit[0] > lit[1] && lit[1] > lit[2], 'extreme highlights get warm halation');
    assert.ok(lit[0] > 10 * right[0] && moved[0] > 10 * left[0], 'glow follows the emitter in the same frame');
    assert.ok(dim[0] > dark[0] && dim[0] > 0 && dim[0] < moved[0] / 20, 'sub-threshold light still scatters');
    assert.equal(dim[0], dim[2], 'dim light stays neutral');
    // Thin MRT supplies normals (-1), adds two bent-normal passes, inlines depth (-1),
    // builds the HDR reflection pyramid (+2), runs SVGF-lite (+3: moments + 2x À-Trous), and runs
    // texture-native Hillaire multi-scatter sky + 32^3 aerial (+4 frame 0, +3 static-sun frame 1!).
    assert.equal(r.bentNormal, true);
    assert.equal(r.skippedNormals, true);
    assert.equal(r.inlineDepth, true);
    assert.equal(r.msaaInlineDepth, false);
    // Two current-image reductions and the half-resolution halo combine follow the last SSR use.
    assert.equal(r.coldPasses, 25, 'first frame builds the Hillaire sky-view LUT and both HDR pyramids');
    assert.equal(r.visualPasses1, 24, 'steady static-sun frame reuses the sky-view LUT');
    assert.equal(r.visualPasses2, 24, 'unchanged output preparation preserves the sky-view LUT');
    assert.equal(r.msaaTexVisualPasses, 25, '4x MSAA Cinematic must resolve depth and rebuild the current HDR pyramid');
    assert.equal(r.msaaVisualPasses, 25, '4x MSAA skyBackdrop must run the same texture-native Cinematic passes');
    assert.equal(r.msaaReceivedJitters.length, 1);
    assert.ok(
      Array.isArray(r.msaaReceivedJitters[0]) &&
        r.msaaReceivedJitters[0].length === 4 &&
        r.msaaReceivedJitters[0][2] === 32 &&
        r.msaaReceivedJitters[0][3] === 32,
      `Cinematic HDR canvas must pass live Halton TAA jitter [jx, jy, w, h] into scene renderer, got ${JSON.stringify(r.msaaReceivedJitters)}`,
    );
    assert.equal(r.visualBloomMode, 'exponential-halo');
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

test('extractVisualCameraAndLightParams resets on accepted visibility changes even at equal draw counts', () => {
  const camera = {layers: {mask: 1}}, scene = {}, state = {};
  const cut = visualSelection => extractVisualCameraAndLightParams({
    camera, scene, nodeFrame: {visualSelection},
  }, state).resetHistory;
  assert.equal(cut([1, 3]), true);
  assert.equal(cut([1, 3]), false);
  assert.equal(cut([1, 4]), true);
  assert.equal(cut([1, 4]), false);
  camera.layers.mask = 1 << 31;
  assert.equal(cut([1, 4]), true);
  assert.equal(cut(null), true);
  assert.equal(cut(null), true);
  assert.equal(cut([1, 4]), true);
  assert.equal(cut([1, 4]), false);
});

test('ArrayCamera depth uses the shared drawing projection while the parent keeps its own lens', async () => {
  const T = await import('../../upstream/three.js/build/three.core.js');
  for (const reversed of [false, true]) {
    const views = [19, 3.6, 5.3, 3.2].map(fov => new T.PerspectiveCamera(fov, 1, 0.062, 12));
    const camera = new T.ArrayCamera(views);
    camera.fov = 76;
    for (const view of [camera, ...views]) {
      view.coordinateSystem = T.WebGPUCoordinateSystem;
      view._reversedDepth = reversed;
      view.updateProjectionMatrix();
    }
    const history = {};
    const read = () => extractVisualCameraAndLightParams({camera}, history);
    const {near, far, fovYRadians} = read();
    assert.ok(Math.abs(near - 0.062) < 1e-12 && Math.abs(far - 12) < 1e-10);
    assert.equal(fovYRadians, 76 * Math.PI / 180);
    assert.deepEqual([camera.near, camera.far], [0.1, 2000]);
    views[0].near = 0.2;
    assert.equal(read().resetHistory, false, 'an uncommitted lens edit leaves the depth mapping unchanged');
    views[0].updateProjectionMatrix();
    const mixed = read();
    assert.equal(mixed.resetHistory, true);
    assert.deepEqual([mixed.near, mixed.far], [camera.near, camera.far]);
  }
});

test('camera history distinguishes a smooth roll or crop from a new view on the same camera', async () => {
  const {PerspectiveCamera, OrthographicCamera} = await import('../../upstream/three.js/build/three.core.js');
  for (const camera of [new PerspectiveCamera(50, 2, 0.1, 100), new OrthographicCamera(-2, 2, 1, -1)]) {
    const state = {};
    const view = (cut, reproject) => {
      camera.updateMatrixWorld();
      const input = {camera: camera.clone(), visualCamera: camera};
      const result = extractVisualCameraAndLightParams(input, state);
      assert.equal(result.resetHistory, cut, camera.type);
      assert.equal(result.prevClipFromCurView !== null, reproject, camera.type);
    };
    view(true, false);
    camera.rotateZ(0.03);
    view(false, true);
    camera.rotateZ(Math.PI / 2);
    view(true, false);
    view(false, false);
    camera.rotateZ(-0.02);
    view(false, true);
    camera.setViewOffset(800, 400, 0, 0, 400, 200);
    view(true, false);
    camera.setViewOffset(800, 400, 0.25, 0.25, 400, 200);
    view(false, true);
    camera.setViewOffset(800, 400, 400, 0.25, 400, 200);
    view(true, false);
    camera.setViewOffset(800, 400, 400, 200, 400, 200);
    view(true, false);
    view(false, false);
    camera.clearViewOffset();
    view(true, false);
    if (camera.isPerspectiveCamera) camera.aspect *= 2;
    else { camera.left *= 2; camera.right *= 2; }
    camera.updateProjectionMatrix();
    view(true, false);
    view(false, false);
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
  const captured = {...camA};
  const queued = extractVisualCameraAndLightParams({camera: captured, visualCamera: camA, scene}, state);
  assert.equal(queued.resetHistory, false, 'a fresh snapshot of the same source camera keeps history');
  const queuedScene = extractVisualCameraAndLightParams({
    camera: captured, visualCamera: camA, scene: {...scene}, visualScene: scene,
  }, state);
  assert.equal(queuedScene.resetHistory, false, 'a fresh pass snapshot retains the source scene identity');
  const sceneCut = extractVisualCameraAndLightParams({camera: camA, scene: {...scene}}, {...state});
  assert.equal(sceneCut.resetHistory, true, 'a second scene using the same camera starts a new history');
  const cut = extractVisualCameraAndLightParams({camera: captured, visualCamera: {...camA}, scene}, {...state});
  assert.equal(cut.resetHistory, true, 'different source cameras with identical transforms still cut');
  const badScene = {get children() { throw Error('scene unavailable'); }};
  assert.throws(() => extractVisualCameraAndLightParams({camera: captured, scene: badScene}, state), /scene unavailable/);
  assert.equal(state.camera, camA, 'failed light extraction must not publish a new pose over the old projection');
  assert.equal(state.scene, scene);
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
  for (const ortho of [false, true]) {
    const view = { ...camMove, isPerspectiveCamera:!ortho, isOrthographicCamera:ortho,
      matrixWorld: {elements:camMove.matrixWorld.elements.slice()},
      matrixWorldInverse: {elements:camMove.matrixWorldInverse.elements.slice()} };
    if (ortho) view.projectionMatrix = {elements:[1,0,0,0, 0,1,0,0, 0,0,-.01,0, 0,0,0,1]};
    const history = {};
    extractVisualCameraAndLightParams({camera:view},history);
    view.matrixWorld.elements[14] = -.25;
    view.matrixWorldInverse.elements[14] = .25;
    const moved = extractVisualCameraAndLightParams({camera:view},history);
    assert.equal(moved.previousViewDepth[2], -1);
    assert.equal(moved.previousViewDepth[3], .25);
  }

  // In a large scene the old five-unit cutoff discarded every orbit step.
  camMove.near = 1;
  camMove.far = 10000;
  const move = x => {
    camMove.matrixWorld.elements[12] = x;
    camMove.matrixWorldInverse.elements[12] = -x;
    return extractVisualCameraAndLightParams({camera: camMove}, mState);
  };
  assert.equal(move(0).resetHistory, true, 'clip range changed');
  const orbit = move(9.5);
  assert.equal(orbit.resetHistory, false);
  assert.equal(orbit.prevClipFromCurView[12], 9.5);
  const jump = move(590);
  assert.equal(jump.resetHistory, true);
  assert.equal(jump.prevClipFromCurView, null, 'a cut discards prior color coordinates');
  assert.equal(move(599.5).prevClipFromCurView[12], 9.5, 'reprojects from the new shot');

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
