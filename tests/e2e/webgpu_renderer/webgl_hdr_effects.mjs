// Actual r186 WebGL canvas output versus the native WebGPU program renderer.
// This is software-adapter correctness evidence, not hardware performance.
// PLAYWRIGHT_MODULE_DIR=/path/to/node_modules/ CHROMIUM_PATH=/path/to/chromium \
//   node tests/e2e/webgpu_renderer/webgl_hdr_effects.mjs
// F3D_CHROMIUM_PACKAGE may supply a serverless Chromium executable and args.
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {readFile, writeFile} from 'node:fs/promises';
import {createRequire} from 'node:module';
import http from 'node:http';
import path from 'node:path';
import {fileURLToPath} from 'node:url';

const repo = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../..');
const {chromium} = createRequire(process.env.PLAYWRIGHT_MODULE_DIR ?? '/opt/node-tools/node_modules/')('playwright');
const pin = '148ef33ecb6d2502ff796d4554abd1549c95d519';
const digest = value => createHash('sha256').update(value).digest('hex');
for (const file of ['build/three.core.js', 'build/three.module.js',
  ...['RenderPass', 'ShaderPass', 'SSAARenderPass', 'TAARenderPass', 'UnrealBloomPass'].map(name => `examples/jsm/postprocessing/${name}.js`)]) {
  const expected = execFileSync('git', ['show', `${pin}:${file}`],
    {cwd: path.join(repo, 'upstream/three.js'), maxBuffer: 16 * 1024 * 1024});
  assert.equal(digest(await readFile(path.join(repo, 'upstream/three.js', file))), digest(expected), `Oracle changed: ${file}`);
}
const server = http.createServer(async (request, response) => {
  try {
    const pathname = new URL(request.url, 'http://localhost').pathname;
    if (pathname === '/') {
      response.setHeader('Content-Type', 'text/html');
      response.end('<!doctype html><script type="importmap">{"imports":{"three":"/upstream/three.js/build/three.module.js"}}</script>');
      return;
    }
    if (pathname === '/favicon.ico') { response.writeHead(204).end(); return; }
    const filename = path.resolve(repo, '.' + decodeURIComponent(pathname));
    if (!filename.startsWith(repo + path.sep)) { response.writeHead(403).end(); return; }
    response.setHeader('Content-Type', /\.m?js$/.test(filename) ? 'text/javascript' : 'application/octet-stream');
    response.end(await readFile(filename));
  } catch (error) { response.writeHead(404).end(String(error)); }
});
await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));
let browser;
const bounded = async (promise, label) => {
  let timer;
  try { return await Promise.race([promise, new Promise((_, reject) => {
    timer = setTimeout(() => reject(new Error(`${label} timed out after 60 seconds`)), 60000);
  })]); } finally { clearTimeout(timer); }
};

async function capture(mode) {
  const page = await browser.newPage({userAgent: 'OpenAI File Downloader, XaiImageApiFetch/1.0'}), browserErrors = [];
  page.on('pageerror', error => browserErrors.push(String(error)));
  page.on('console', message => { if (message.type() === 'error') browserErrors.push(message.text()); });
  try {
    await page.goto(`http://127.0.0.1:${server.address().port}/`);
    const result = await bounded(page.evaluate(async mode => {
      const T = await import('three');
      const {ShaderPass} = await import('/upstream/three.js/examples/jsm/postprocessing/ShaderPass.js');
      const {RenderPass} = await import('/upstream/three.js/examples/jsm/postprocessing/RenderPass.js');
      const {TAARenderPass} = await import('/upstream/three.js/examples/jsm/postprocessing/TAARenderPass.js');
      const {UnrealBloomPass} = await import('/upstream/three.js/examples/jsm/postprocessing/UnrealBloomPass.js');
      const Renderer = mode === 'source' ? T.WebGLRenderer
        : (await import('/tools/ingest/three_renderer.mjs')).createWebGLRendererClass(T);
      const frames = [], errors = [], observations = [];
      for (const type of [T.HalfFloatType, T.FloatType]) {
        const canvas = document.createElement('canvas'); document.body.appendChild(canvas);
        const renderer = new Renderer({canvas, outputBufferType: type, antialias: false, alpha: false});
        const geometry = new T.PlaneGeometry(2, 2), material = new T.ShaderMaterial({
          uniforms: {scale: {value: 1}},
          vertexShader: 'varying vec2 vUv; void main(){vUv=uv;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0);}',
          fragmentShader: `varying vec2 vUv; uniform float scale;
            void main(){gl_FragColor=vec4(vec3(vUv.x*4.0+.125,vUv.y*2.0+.0625,.3125)*scale,1.0);
            #include <tonemapping_fragment>
            #include <colorspace_fragment>
            }`,
          depthTest: false, depthWrite: false,
        });
        const scene = new T.Scene(); scene.add(new T.Mesh(geometry, material));
        const camera = new T.OrthographicCamera(-1, 1, 1, -1, .1, 10); camera.position.z = 1;
        const other = new T.Scene(), otherMaterial = new T.MeshBasicMaterial({color: new T.Color(.125, 1.75, .5)});
        other.add(new T.Mesh(geometry, otherMaterial));
        const effect = () => new ShaderPass({uniforms: {tDiffuse: {value: null}, gain: {value: .5}},
          vertexShader: 'varying vec2 vUv; void main(){vUv=uv;gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0);}',
          fragmentShader: 'uniform sampler2D tDiffuse; uniform float gain; varying vec2 vUv; void main(){vec4 c=texture2D(tDiffuse,vUv);gl_FragColor=vec4(c.rgb*gain,c.a);}',
        });
        const first = effect(), second = effect(), renderPass = new RenderPass(other, camera);
        const shadows = new T.Scene(), outerCamera = camera.clone(), innerCamera = camera.clone();
        outerCamera.layers.enable(1);
        const receiverMaterial = new T.MeshLambertMaterial({color: 0xffffff});
        const casterMaterial = new T.MeshBasicMaterial({side: T.DoubleSide});
        const receiver = new T.Mesh(geometry, receiverMaterial), caster = new T.Mesh(geometry, casterMaterial);
        receiver.receiveShadow = true; caster.castShadow = true;
        caster.position.z = .35; caster.scale.x = .35; caster.layers.set(1);
        const light = new T.DirectionalLight(0xffffff, 2); light.castShadow = true;
        light.position.set(0, 0, 2); light.shadow.mapSize.set(32, 32);
        Object.assign(light.shadow.camera, {left: -1, right: 1, top: 1, bottom: -1, near: .1, far: 4});
        light.shadow.camera.updateProjectionMatrix();
        shadows.add(receiver, caster, light, light.target, new T.AmbientLight(0xffffff, .1));
        const shadowPass = new RenderPass(shadows, innerCamera);
        const physical = new T.MeshPhysicalMaterial({color: 0xd0c080, metalness: .15, roughness: .65});
        physical.shadowSide = T.DoubleSide;
        const taa = new TAARenderPass(shadows, innerCamera); taa.sampleLevel = 1;
        const bloom = new UnrealBloomPass(new T.Vector2(32, 16), .75, .2, .1);
        let device, originalSubmit, current = null, readback = null, format;
        try {
          if (mode === 'candidate') {
            await renderer.init(); device = renderer._device;
            device.addEventListener('uncapturederror', event => { errors.push(event.error.message); event.preventDefault(); });
            const context = canvas.getContext('webgpu'), acquire = context.getCurrentTexture.bind(context);
            context.getCurrentTexture = () => (current = acquire());
            originalSubmit = device.queue.submit.bind(device.queue);
            device.queue.submit = commands => {
              originalSubmit(commands);
              if (!current || !readback) return;
              format = current.format;
              const encoder = device.createCommandEncoder();
              encoder.copyTextureToBuffer({texture: current}, {buffer: readback, bytesPerRow: 256}, [canvas.width, canvas.height]);
              originalSubmit([encoder.finish()]);
            };
          }
          renderer.setSize(32, 16, false); renderer.toneMappingExposure = 1.25;
          const cases = [
            {name: 'no-tone-bypass', tone: T.NoToneMapping, space: T.LinearSRGBColorSpace},
            {name: 'reinhard-linear', tone: T.ReinhardToneMapping, space: T.LinearSRGBColorSpace},
            {name: 'aces-srgb', tone: T.ACESFilmicToneMapping, space: T.SRGBColorSpace},
            {name: 'linear-srgb', tone: T.LinearToneMapping, space: T.SRGBColorSpace},
            {name: 'one-effect', tone: T.NoToneMapping, space: T.LinearSRGBColorSpace, effects: [first]},
            {name: 'two-effects', tone: T.ReinhardToneMapping, space: T.SRGBColorSpace, effects: [first, second]},
            {name: 'disabled-effect', tone: T.ReinhardToneMapping, space: T.SRGBColorSpace, effects: [first, second], disabled: true},
            {name: 'no-swap-effect', tone: T.ReinhardToneMapping, space: T.SRGBColorSpace, effects: [first], noSwap: true},
            {name: 'render-pass', tone: T.ReinhardToneMapping, space: T.SRGBColorSpace, effects: [renderPass, second]},
            {name: 'outer-shadow-left', tone: T.ReinhardToneMapping, space: T.SRGBColorSpace, effects: [shadowPass, second], casterX: -.45},
            {name: 'outer-shadow-right', tone: T.ReinhardToneMapping, space: T.SRGBColorSpace, effects: [shadowPass, second], casterX: .45},
            {name: 'physical-taa', tone: T.ReinhardToneMapping, space: T.SRGBColorSpace, effects: [taa], casterX: .45, physical: true},
            {name: 'physical-taa-bloom', tone: T.ReinhardToneMapping, space: T.SRGBColorSpace, effects: [taa, bloom], casterX: .45, physical: true},
            {name: 'physical-history-start', tone: T.ReinhardToneMapping, space: T.SRGBColorSpace, effects: [taa, bloom], casterX: -.45, physical: true, history: 2},
            {name: 'physical-history-advance', tone: T.ReinhardToneMapping, space: T.SRGBColorSpace, effects: [taa, bloom], casterX: .45, physical: true, history: 4},
            {name: 'resized-effects', tone: T.ACESFilmicToneMapping, space: T.SRGBColorSpace, effects: [first, second], resize: true},
            {name: 'effects-removed', tone: T.ReinhardToneMapping, space: T.LinearSRGBColorSpace},
          ];
          for (const profile of cases) {
            try {
            current = null; readback?.destroy(); readback = null;
            first.enabled = !profile.disabled; first.needsSwap = !profile.noSwap;
            first.uniforms.gain.value = .5; second.uniforms.gain.value = .75;
            renderer.toneMapping = profile.tone; renderer.outputColorSpace = profile.space;
            const shadowFrame = profile.casterX !== undefined;
            taa.accumulate = !!profile.history;
            renderer.shadowMap.enabled = shadowFrame;
            if (shadowFrame) {
              caster.position.x = profile.casterX; renderer.shadowMap.type = T.BasicShadowMap;
              caster.material = profile.physical ? physical : casterMaterial;
              receiver.material = profile.physical ? physical : receiverMaterial;
              renderer.shadowMap.autoUpdate = light.shadow.autoUpdate = false;
              renderer.shadowMap.needsUpdate = light.shadow.needsUpdate = true;
            }
            renderer.setEffects(profile.effects ?? null);
            if (profile.resize) renderer.setSize(48, 24, false);
            const width = canvas.width, height = canvas.height;
            if (device) readback = device.createBuffer({size: 256 * height,
              usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ});
            renderer.render(shadowFrame ? shadows : scene, shadowFrame ? outerCamera : camera);
            if (shadowFrame && (light.shadow.needsUpdate || renderer.shadowMap.needsUpdate))
              throw Error(`${profile.name}: outer shadow update was not consumed`);
            if (profile.history && taa.accumulateIndex !== profile.history)
              throw Error(`${profile.name}: the TAA history did not advance`);
            const pixels = new Uint8Array(width * height * 4);
            if (device) {
              await renderer.waitForGPU();
              if (!current) throw Error(`${profile.name}: no native canvas draw`);
              await readback.mapAsync(GPUMapMode.READ);
              const bytes = new Uint8Array(readback.getMappedRange());
              for (let y = 0; y < height; y++) pixels.set(bytes.subarray(y * 256, y * 256 + width * 4), y * width * 4);
              readback.unmap();
              if (format.startsWith('bgra')) for (let i = 0; i < pixels.length; i += 4)
                [pixels[i], pixels[i + 2]] = [pixels[i + 2], pixels[i]];
            } else {
              const gl = renderer.getContext(), bottomUp = new Uint8Array(pixels.length);
              gl.readPixels(0, 0, width, height, gl.RGBA, gl.UNSIGNED_BYTE, bottomUp);
              if (gl.getError() !== gl.NO_ERROR) throw Error(`${profile.name}: WebGL readback failed`);
              for (let y = 0; y < height; y++) pixels.set(bottomUp.subarray((height - 1 - y) * width * 4,
                (height - y) * width * 4), y * width * 4);
            }
            if (renderer.getRenderTarget() !== null || renderer.toneMapping !== profile.tone)
              throw Error(`${profile.name}: output leaked renderer state`);
            frames.push({name: `${type === T.HalfFloatType ? 'half' : 'float'}/${profile.name}`, width, height, pixels: Array.from(pixels)});
            } catch (error) { throw new Error(`${mode}/${type}/${profile.name}: ${error.message}`, {cause: error}); }
          }
          observations.push({type, route: renderer.info.f3d?.route, draws: renderer.info.f3d?.nativeDrawCalls});
        } finally {
          readback?.destroy();
          current = readback = null;
          if (device) device.queue.submit = originalSubmit;
          first.dispose(); second.dispose(); renderPass.dispose(); shadowPass.dispose();
          taa.dispose(); bloom.dispose(); physical.dispose(); receiverMaterial.dispose(); casterMaterial.dispose(); light.shadow.dispose();
          geometry.dispose(); material.dispose(); otherMaterial.dispose(); renderer.dispose(); canvas.remove();
        }
      }
      return {frames, errors, observations};
    }, mode), `${mode} WebGL HDR output`);
    assert.deepEqual(browserErrors, [], `${mode} browser errors`);
    assert.deepEqual(result.errors, [], `${mode} GPU errors`);
    return result;
  } finally { await page.close(); }
}

try {
  const pack = process.env.F3D_CHROMIUM_PACKAGE ? (await import(process.env.F3D_CHROMIUM_PACKAGE)).default : null;
  // Native canvas readback needs the normal separate GPU process on this
  // software host. Serverless Chromium's in-process default loses the device.
  browser = await chromium.launch({headless: true, executablePath: pack ? await pack.executablePath() : process.env.CHROMIUM_PATH,
    args: [...(pack?.args ?? ['--no-sandbox', '--no-zygote']).filter(argument =>
      argument !== '--in-process-gpu' && argument !== '--single-process'), '--renderer-process-limit=1',
      '--enable-unsafe-webgpu', '--enable-features=Vulkan', '--use-vulkan=swiftshader', '--use-angle=swiftshader', '--enable-unsafe-swiftshader']});
  const source = await capture('source');
  console.log(JSON.stringify({phase: 'source', frames: source.frames.length, errors: source.errors.length}));
  const candidate = await capture('candidate');
  for (const observation of candidate.observations) assert.equal(observation.route, 'general-webgpu');
  assert.equal(candidate.frames.length, source.frames.length);
  const comparisons = source.frames.map((expected, index) => {
    const actual = candidate.frames[index];
    assert.equal(actual.name, expected.name); assert.equal(actual.width, expected.width); assert.equal(actual.height, expected.height);
    let maxError = 0, differingBytes = 0;
    for (let i = 0; i < expected.pixels.length; i++) {
      const error = Math.abs(expected.pixels[i] - actual.pixels[i]);
      maxError = Math.max(maxError, error); differingBytes += Number(error !== 0);
    }
    return {name: expected.name, maxError, differingBytes};
  });
  if (process.env.F3D_HDR_EFFECTS_OUTPUT) await writeFile(process.env.F3D_HDR_EFFECTS_OUTPUT,
    JSON.stringify({source, candidate, comparisons}));
  for (const comparison of comparisons) assert.ok(comparison.maxError <= 2,
    `${comparison.name}: maximum channel error ${comparison.maxError} exceeds 2`);
  for (const type of ['half', 'float']) {
    const frame = name => source.frames.find(frame => frame.name === `${type}/${name}`).pixels;
    assert.notDeepEqual(frame('one-effect'), frame('no-tone-bypass'));
    assert.notDeepEqual(frame('two-effects'), frame('disabled-effect'));
    assert.notDeepEqual(frame('render-pass'), frame('two-effects'));
    assert.notDeepEqual(frame('physical-taa'), frame('physical-taa-bloom'));
    assert.notDeepEqual(frame('physical-history-start'), frame('physical-history-advance'));
    const left = frame('outer-shadow-left'), right = frame('outer-shadow-right');
    const channel = (image, x) => image[4 * (8 * 32 + x)];
    assert.ok(channel(left, 8) + 30 < channel(right, 8) && channel(right, 24) + 30 < channel(left, 24),
      'Only the outer camera sees the occluder, and moving it must move the shadow in the inner effect image');
  }
  console.log(JSON.stringify({case: 'webgl_hdr_effects', status: 'pass', sourcePin: pin,
    frames: comparisons, rgbaBytes: source.frames.reduce((sum, frame) => sum + frame.pixels.length, 0),
    maxChannelTolerance: 2, gpuErrors: 0, browserVersion: browser.version(), route: 'general-webgpu'}));
} catch (error) { console.error(JSON.stringify({status: 'failed', message: String(error.stack).slice(0, 8000)})); process.exitCode = 1; }
finally { await browser?.close(); await new Promise(resolve => server.close(resolve)); }
