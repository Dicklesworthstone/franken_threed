// Pinned SSAA/TAA loops with queued deformation, line and wireframe shadows.
// Both color and receiver-shadow pixels use the actual WebGL source oracle.
// F3D_PASS_SHADOW_UPDATES=renderer,light selects a small manual-update SSAA proof.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {mkdtemp, readFile, writeFile} from 'node:fs/promises';
import http from 'node:http';
import {createRequire} from 'node:module';
import {tmpdir} from 'node:os';
import path from 'node:path';
import {fileURLToPath, pathToFileURL} from 'node:url';
import {buildModuleGraph} from '../../../tools/ingest/module_graph.mjs';
import {f3dRollupPlugin, rendererRoutePlugin} from '../../../tools/ingest/bundler.mjs';
import {evaluateGraphRoutes, extractGraphRoutingFacts} from '../../../tools/ingest/route_bridge.mjs';
import {decideRendererRoute} from '../../../tools/compat/route_decider.mjs';

const repo = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../..');
const {chromium} = createRequire(process.env.PLAYWRIGHT_MODULE_DIR ?? '/opt/node-tools/node_modules/')('playwright');
const {rollup} = createRequire(path.join(repo, 'tools/package.json'))('rollup');
const pin = '148ef33ecb6d2502ff796d4554abd1549c95d519';
const upstream = path.join(repo, 'upstream/three.js');
for (const [file, expected] of [
  ['three.core.js', '9edde002b066a9a05676a6127f67735b62baf399bdea529f2f7e31657da769e6'],
  ['three.module.js', '9052042d676cb0fdc1ddfefe193053f34b7ac0513a616fdac4535d49987812ea'],
]) assert.equal(createHash('sha256').update(await readFile(path.join(upstream, 'build', file))).digest('hex'), expected);
const select = (value, allowed) => {
  const selected = value ? value.split(',') : allowed;
  assert.ok(selected.length && selected.every(name => allowed.includes(name)), `Expected one or more of ${allowed}`);
  return [...new Set(selected)];
};
const manualScopes = process.env.F3D_PASS_SHADOW_UPDATES
  ? select(process.env.F3D_PASS_SHADOW_UPDATES, ['renderer', 'light']) : [];
const kinds = manualScopes.length ? ['instanced'] : select(process.env.F3D_PASS_SHADOW_KINDS,
  ['instanced', 'skinned', 'morph', 'line', 'segments', 'loop', 'wireframe', 'points']);
const effects = manualScopes.length ? ['ssaa'] : select(process.env.F3D_PASS_SHADOW_EFFECTS, ['ssaa', 'taa']);
const maps = manualScopes.length ? ['basic'] : select(process.env.F3D_PASS_SHADOW_MAPS, ['basic', 'vsm']);
const three = pathToFileURL(path.join(upstream, 'build/three.module.js')).href;
const names = ['EffectComposer', 'SSAARenderPass', 'TAARenderPass', 'ShaderPass'];
const imports = Object.fromEntries(names.map(name => [name,
  pathToFileURL(path.join(upstream, `examples/jsm/postprocessing/${name}.js`)).href]));
imports.three = three;
imports.CopyShader = pathToFileURL(path.join(upstream, 'examples/jsm/shaders/CopyShader.js')).href;
const dir = await mkdtemp(path.join(tmpdir(), 'f3d-pass-shadows-')), proof = path.join(dir, 'proof.html');
await writeFile(proof, `<script type="importmap">${JSON.stringify({imports})}</script><script type="module">
import * as T from 'three';
${names.map(name => `import {${name}} from '${name}';`).join('\n')}
const renderer = new T.WebGLRenderer(), scene = new T.Scene(), camera = new T.OrthographicCamera();
const composer = new EffectComposer(renderer);
composer.addPass(new SSAARenderPass(scene, camera));
composer.addPass(new TAARenderPass(scene, camera)); composer.render();
</script>`);
const graph = await buildModuleGraph(proof);
assert.deepEqual(extractGraphRoutingFacts(graph).escapes, []);
assert.equal(evaluateGraphRoutes(graph, decideRendererRoute, {generalWebGPUAvailable: true,
  generalWebGLAvailable: true, hostCapabilities: {hasWebGPU: true, hasWebGL: true}})[0].decision.route, 'general-webgpu');
const records = Object.entries(graph.modules).filter(([, module]) => module.postprocessing_transform)
  .map(([id, module]) => ({id, ...module.postprocessing_transform}));
for (const name of ['SSAARenderPass.js', 'TAARenderPass.js']) assert.ok(records.some(record => record.name === name));
const entry = pathToFileURL(path.join(dir, 'entry.mjs')).href;
const entrySource = `export * as T from 'three';\n` + names.map(name => `export {${name}} from '${name}';`).join('\n') +
  `\nexport {CopyShader} from 'CopyShader';`;
const bundles = new Map();
async function build(mode) {
  const route = mode === 'candidate' ? rendererRoutePlugin({targets: [{url: three, exportName: 'WebGLRenderer'}],
    postprocessingTransforms: records}) : null;
  const bundle = await rollup({input: entry, treeshake: false,
    plugins: [...(route ? [route] : []), f3dRollupPlugin({mapBaseUrl: entry,
      importMap: {imports}, inlineModules: new Map([[entry, entrySource]])})],
    onwarn(warning, warn) { if (warning.code !== 'CIRCULAR_DEPENDENCY') warn(warning); }});
  try { bundles.set(`/${mode}.mjs`, (await bundle.generate({format: 'es', inlineDynamicImports: true})).output[0].code); }
  finally { await bundle.close(); }
  if (route) assert.deepEqual(route.api.routedModules, [three]);
}
const server = http.createServer((request, response) => {
  const pathname = new URL(request.url, 'http://localhost').pathname;
  if (pathname === '/') { response.setHeader('Content-Type', 'text/html'); response.end('<!doctype html>'); }
  else if (pathname === '/favicon.ico') response.writeHead(204).end();
  else if (bundles.has(pathname)) { response.setHeader('Content-Type', 'text/javascript'); response.end(bundles.get(pathname)); }
  else response.writeHead(404).end();
});
await new Promise(resolve => server.listen(0, '127.0.0.1', resolve));

async function capture(mode) {
  await build(mode);
  const browser = await chromium.launch({headless: true,
    executablePath: process.env.CHROMIUM_PATH ?? '/opt/pw-browsers/chromium',
    args: ['--no-sandbox', '--no-zygote', '--renderer-process-limit=1', '--enable-unsafe-webgpu',
      '--enable-features=Vulkan', '--use-vulkan=swiftshader', '--use-angle=swiftshader', '--enable-unsafe-swiftshader']});
  try {
    const page = await browser.newPage({userAgent: 'OpenAI File Downloader, XaiImageApiFetch/1.0'}), browserErrors = [];
    page.on('pageerror', error => browserErrors.push(String(error)));
    page.on('console', message => { if (message.type() === 'error') browserErrors.push(message.text()); });
    await page.goto(`http://127.0.0.1:${server.address().port}/`);
    const result = await page.evaluate(async ({mode, kinds, effects, maps, manualScopes}) => {
      const {T, EffectComposer, SSAARenderPass, TAARenderPass, ShaderPass, CopyShader} = await import(`/${mode}.mjs`);
      const renderer = new T.WebGLRenderer({antialias: false}), errors = [], frames = [], observations = [];
      document.body.appendChild(renderer.domElement);
      try {
        if (mode === 'candidate') {
          await renderer.init();
          renderer._device.addEventListener('uncapturederror', event => errors.push(event.error.message));
        }
        const width = manualScopes.length ? 64 : 96, height = 64;
        renderer.setSize(width, height, false); renderer.outputColorSpace = T.LinearSRGBColorSpace; renderer.toneMapping = T.NoToneMapping;
        renderer.shadowMap.enabled = true;
        renderer.setClearColor(0x102030, 1);
        for (const map of maps) for (const kind of kinds) for (const family of effects)
        for (const scope of manualScopes.length ? manualScopes : ['automatic']) {
          const label = `${map}/${kind}/${family}${scope === 'automatic' ? '' : `/${scope}`}`;
          renderer.shadowMap.type = map === 'vsm' ? T.VSMShadowMap : T.BasicShadowMap;
          const scene = new T.Scene(), camera = new T.OrthographicCamera(-2.25, 2.25, 1.5, -1.5, .1, 20);
          camera.position.z = 6; camera.updateMatrixWorld();
          scene.background = new T.Color(.025, .04, .06);
          const floor = new T.Mesh(new T.PlaneGeometry(4.5, 3), new T.MeshLambertMaterial({color: 0xc0c9d0}));
          floor.receiveShadow = true; scene.add(floor);
          const sun = new T.DirectionalLight(0xffffff, 2.4); sun.position.set(-6, 1, 6); sun.castShadow = true;
          sun.shadow.mapSize.set(128, 128); sun.shadow.bias = -.0001;
          Object.assign(sun.shadow.camera, {left: -5, right: 5, top: 4, bottom: -4, near: .1, far: 20});
          sun.shadow.camera.updateProjectionMatrix(); scene.add(sun, sun.target, new T.AmbientLight(0xffffff, .15));
          const controls = scope === 'renderer' ? renderer.shadowMap : sun.shadow;
          if (scope !== 'automatic') { controls.autoUpdate = false; controls.needsUpdate = true; }
          const makeCaster = offscreen => {
            const color = offscreen ? 0x80b461 : 0xd16b33;
            let geometry, material;
            if (kind === 'points') {
              // Use the wireframe grid's vertices once each. Its spacing
              // leaves a measurable interior even for one-texel depth points.
              geometry = new T.PlaneGeometry(.8, 1, 32, 32);
              geometry.setIndex(null);
              material = new T.PointsMaterial({color, size: 1});
            } else if (['line', 'segments', 'loop'].includes(kind)) {
              // Dense parallel strokes make a shadow interior rather than
              // measuring only one-pixel rasterization boundary choices.
              const positions = [], rows = 48;
              for (let row = 0; row <= rows; row++) {
                const y = row / rows - .5, sign = row % 2 ? -1 : 1;
                positions.push(-.4 * sign, y, 0, .4 * sign, y, 0);
              }
              geometry = new T.BufferGeometry().setAttribute('position', new T.Float32BufferAttribute(positions, 3));
              material = new T.LineBasicMaterial({color});
            } else {
              geometry = kind === 'wireframe' ? new T.PlaneGeometry(.8, 1, 32, 32)
                : new T.BoxGeometry(.45, .7, .35, 1, 4, 1);
              material = new T.MeshLambertMaterial({color, wireframe: kind === 'wireframe'});
            }
            let mesh, tip = null;
            if (kind === 'instanced') mesh = new T.InstancedMesh(geometry, material, 2);
            else if (kind === 'points') mesh = new T.Points(geometry, material);
            else if (kind === 'line') mesh = new T.Line(geometry, material);
            else if (kind === 'segments') mesh = new T.LineSegments(geometry, material);
            else if (kind === 'loop') mesh = new T.LineLoop(geometry, material);
            else if (kind === 'wireframe') mesh = new T.Mesh(geometry, material);
            else if (kind === 'skinned') {
              const indices = [], weights = [], position = geometry.attributes.position;
              for (let i = 0; i < position.count; i++) {
                const weight = (position.getY(i) + .35) / .7;
                indices.push(0, 1, 0, 0); weights.push(1 - weight, weight, 0, 0);
              }
              geometry.setAttribute('skinIndex', new T.Uint16BufferAttribute(indices, 4));
              geometry.setAttribute('skinWeight', new T.Float32BufferAttribute(weights, 4));
              mesh = new T.SkinnedMesh(geometry, material);
              const root = new T.Bone(); tip = new T.Bone(); root.position.y = -.35; tip.position.y = .7;
              root.add(tip); mesh.add(root); mesh.bind(new T.Skeleton([root, tip]));
            } else {
              const target = geometry.attributes.position.clone();
              for (let i = 0; i < target.count; i++) {
                const y = target.getY(i);
                target.setXYZ(i, target.getX(i) * (1.6 + y) + y * .4, y * 1.15, target.getZ(i));
              }
              geometry.morphAttributes.position = [target]; mesh = new T.Mesh(geometry, material);
            }
            mesh.position.set(offscreen ? -3.25 : .2, offscreen ? .1 : .35, offscreen ? 2.5 : .8);
            mesh.castShadow = true; scene.add(mesh);
            return {mesh, tip, offscreen};
          };
          const visible = makeCaster(false), hidden = makeCaster(true), casters = [visible, hidden];
          const pose = step => {
            if (map === 'vsm') { sun.shadow.radius = 1 + step * .5; sun.shadow.blurSamples = 3 + step * 2; }
            for (const {mesh, tip, offscreen} of casters) {
              if (kind === 'instanced') {
                mesh.count = step === 1 ? 1 : 2;
                for (let i = 0; i < 2; i++) mesh.setMatrixAt(i, new T.Matrix4().makeTranslation(
                  i * .6 - .3 + step * .08, i * -.65 + step * .14, 0));
                mesh.instanceMatrix.needsUpdate = true; mesh.computeBoundingSphere();
              } else if (tip) { tip.rotation.z = -.65 + step * .65; mesh.boundingSphere = null; }
              else if (kind === 'morph') mesh.morphTargetInfluences[0] = .1 + step * .45;
              else {
                // Mutate the source attribute between queued accepted frames.
                // Its GPU-upload history, not its later CPU array, is rendered.
                const position = mesh.geometry.attributes.position;
                for (let i = 0; i < position.count; i++)
                  position.setZ(i, Math.sin(position.getY(i) * 4) * step * .12);
                position.needsUpdate = true; mesh.geometry.boundingSphere = null;
                mesh.rotation.z = step * .13;
              }
              mesh.position.y = (offscreen ? .1 : .35) + step * .08;
            }
            scene.updateMatrixWorld(true);
          };
          pose(0);
          const frustum = new T.Frustum().setFromProjectionMatrix(new T.Matrix4().multiplyMatrices(camera.projectionMatrix,
            camera.matrixWorldInverse), T.WebGLCoordinateSystem);
          if (hidden.mesh.intersectsFrustum(frustum)) throw Error(`${kind}: shadow-only caster must be outside the color view`);
          const target = new T.WebGLRenderTarget(width, height, {type: T.HalfFloatType});
          const composer = new EffectComposer(renderer, target); composer.renderToScreen = false;
          const effect = family === 'ssaa' ? new SSAARenderPass(scene, camera) : new TAARenderPass(scene, camera);
          effect.sampleLevel = 1; effect.unbiased = true; composer.addPass(effect);
          const output = new T.WebGLRenderTarget(width, height), copy = new ShaderPass(CopyShader);
          const cameraState = () => ({projection: camera.projectionMatrix.elements.slice(),
            inverse: camera.projectionMatrixInverse.elements.slice(), viewEnabled: camera.view?.enabled === true});
          const snapshot = (name, activeComposer = composer) => {
            activeComposer.render(.016);
            if (camera.view?.enabled) throw Error(`${kind}/${family}: pass leaked a camera jitter`);
            copy.render(renderer, output, activeComposer.readBuffer);
            const frame = {name: `${label}/${name}`, width, height, camera: cameraState()}; frames.push(frame);
            const pixels = new Uint8Array(width * height * 4);
            return renderer.readRenderTargetPixelsAsync(output, 0, 0, width, height, pixels)
              .then(() => { frame.pixels = Array.from(pixels); });
          };
          try {
            if (scope !== 'automatic') {
              const checkpoints = [];
              const manualSnapshot = async (name, activeComposer = composer) => {
                const pending = snapshot(name, activeComposer);
                checkpoints.push({name, needsUpdate: controls.needsUpdate});
                if (controls.needsUpdate) throw Error(`${label}/${name}: one-shot request was not consumed synchronously`);
                await pending;
              };
              await manualSnapshot('initial');
              // This object cannot change color pixels directly. Its moved
              // shadow must remain frozen until the explicit refresh below.
              hidden.mesh.position.y += .7; scene.updateMatrixWorld(true);
              await manualSnapshot('frozen');
              controls.needsUpdate = true;
              await manualSnapshot('refresh');
              const nextTarget = new T.WebGLRenderTarget(width, height, {type: T.HalfFloatType});
              const nextComposer = new EffectComposer(renderer, nextTarget); nextComposer.renderToScreen = false;
              const nextEffect = new SSAARenderPass(scene, camera);
              nextEffect.sampleLevel = 1; nextEffect.unbiased = true; nextComposer.addPass(nextEffect);
              try {
                hidden.mesh.position.y -= 1.4; scene.updateMatrixWorld(true);
                // A fresh SSAA pass owns a different sample target, but must
                // sample the same frozen physical shadow map.
                await manualSnapshot('target-switch', nextComposer);
                hidden.mesh.castShadow = false; controls.needsUpdate = true;
                await manualSnapshot('no-offscreen-shadow', nextComposer);
                if (mode === 'candidate') await renderer.waitForGPU();
                observations.push({name: label, checkpoints});
              } finally { nextEffect.dispose(); nextComposer.dispose(); }
              continue;
            }
            await snapshot('cold');
            hidden.mesh.castShadow = false; await snapshot('no-offscreen-shadow'); hidden.mesh.castShadow = true;
            const pending = [];
            if (family === 'taa') effect.accumulate = true;
            for (let step = 0; step < 3; step++) {
              pose(step); pending.push(snapshot(`queued-${step}`));
            }
            // These source edits occur after every accepted render, before any
            // of the candidate's queued preparation/readbacks can complete.
            for (const {mesh, tip} of casters) {
              mesh.castShadow = false; mesh.position.x = 100;
              if (kind === 'instanced') { mesh.count = 0; mesh.instanceMatrix.array.fill(0); }
              else if (tip) tip.rotation.z = 2.5;
              else if (kind === 'morph') mesh.morphTargetInfluences[0] = -3;
              else { mesh.geometry.attributes.position.array.fill(100); mesh.geometry.attributes.position.needsUpdate = true; }
            }
            scene.updateMatrixWorld(true);
            const edited = casters.map(({mesh, tip}) => [mesh.position.x, mesh.count ?? null,
              tip?.rotation.z ?? mesh.morphTargetInfluences?.[0] ?? null, mesh.castShadow]);
            await Promise.all(pending);
            observations.push({name: `${map}/${kind}/${family}`, edited, afterDrain: casters.map(({mesh, tip}) =>
              [mesh.position.x, mesh.count ?? null, tip?.rotation.z ?? mesh.morphTargetInfluences?.[0] ?? null, mesh.castShadow]),
            accumulateIndex: effect.accumulateIndex ?? null});
            if (mode === 'candidate') await renderer.waitForGPU();
          } finally {
            renderer.shadowMap.autoUpdate = true; renderer.shadowMap.needsUpdate = false;
            copy.dispose(); output.dispose(); effect.dispose(); composer.dispose(); sun.shadow.dispose();
            floor.geometry.dispose(); floor.material.dispose();
            for (const {mesh} of casters) { mesh.geometry.dispose(); mesh.material.dispose(); mesh.skeleton?.dispose(); mesh.dispose?.(); }
          }
        }
        if (mode === 'candidate') await renderer.waitForGPU();
        return {frames, observations, errors, route: renderer.info.f3d?.route ?? 'source',
          nativeDrawCalls: renderer.info.f3d?.nativeDrawCalls ?? null};
      } catch (error) { return {failure: error.stack, frames, observations, errors}; }
      finally { renderer.dispose(); }
    }, {mode, kinds, effects, maps, manualScopes});
    result.browserVersion = browser.version(); result.browserErrors = browserErrors;
    return result;
  } finally { await browser.close(); }
}

try {
  const source = await capture('source'), candidate = await capture('candidate');
  await writeFile(path.join(dir, 'results.json'), JSON.stringify({source, candidate}));
  for (const [name, result] of Object.entries({source, candidate})) {
    assert.equal(result.failure, undefined, `${name}: ${result.failure}; ${dir}/results.json`);
    assert.deepEqual(result.errors, [], name); assert.deepEqual(result.browserErrors, [], name);
    for (const observation of result.observations) if (observation.edited)
      assert.deepEqual(observation.afterDrain, observation.edited, `${name}/${observation.name}: draining must not restore an old public pose`);
  }
  assert.equal(candidate.route, 'general-webgpu'); assert.ok(candidate.nativeDrawCalls > 0);
  assert.deepEqual(candidate.observations, source.observations); assert.equal(candidate.frames.length, source.frames.length);
  const shadowRegions = [];
  for (let index = 0; index < source.frames.length; index += 5) {
    const frame = source.frames[index], clear = source.frames[index + (manualScopes.length ? 4 : 1)], changed = new Set();
    for (let pixel = 0; pixel < frame.width * frame.height; pixel++)
      if (Math.max(...[0, 1, 2].map(channel => clear.pixels[pixel * 4 + channel] - frame.pixels[pixel * 4 + channel])) > 32)
        changed.add(pixel);
    // The only scene edit here disables a caster outside the color frustum.
    // Interior changed pixels therefore isolate its receiver shadow, so a
    // small missing shadow cannot hide inside the full-image error allowance.
    const interior = [...changed].filter(pixel => {
      const x = pixel % frame.width, y = Math.floor(pixel / frame.width);
      return x > 0 && x < frame.width - 1 && y > 0 && y < frame.height - 1 &&
        [-1, 0, 1].every(dy => [-1, 0, 1].every(dx => changed.has(pixel + dy * frame.width + dx)));
    });
    assert.ok(interior.length >= 8, `${frame.name}: offscreen caster must produce a visible receiver shadow`);
    let over = 0;
    for (const pixel of interior) if ([0, 1, 2, 3].some(channel =>
      Math.abs(frame.pixels[pixel * 4 + channel] - candidate.frames[index].pixels[pixel * 4 + channel]) > 12)) over++;
    assert.ok(over / interior.length <= .02, `${frame.name}: ${over}/${interior.length} receiver-shadow pixels exceed existing tolerance`);
    shadowRegions.push({checkpoint: frame.name, receiverShadowPixels: interior.length, pixelsOverTolerance: over});
    if (manualScopes.length) {
      for (const [name, result] of Object.entries({source, candidate})) {
        assert.deepEqual(result.frames[index + 1].pixels, result.frames[index].pixels,
          `${name}/${frame.name}: moving an offscreen caster must not change a frozen shadow`);
        assert.deepEqual(result.frames[index + 3].pixels, result.frames[index + 2].pixels,
          `${name}/${frame.name}: switching targets must retain the refreshed shadow`);
      }
      assert.notDeepEqual(source.frames[index + 2].pixels, source.frames[index].pixels,
        `${frame.name}: a requested source shadow update must affect pixels`);
    } else {
      assert.notDeepEqual(source.frames[index + 2].pixels, source.frames[index + 3].pixels,
        `${frame.name}: source pose/count changes must affect pixels`);
    }
  }
  const results = source.frames.map((reference, i) => {
    const actual = candidate.frames[i]; assert.equal(actual.name, reference.name);
    assert.deepEqual(actual.camera, reference.camera, `${reference.name}: source camera restoration`);
    assert.equal(actual.pixels.length, reference.pixels.length);
    let maxError = 0, differingBytes = 0, over = 0;
    for (let pixel = 0; pixel < reference.pixels.length; pixel += 4) {
      let worst = 0;
      for (let channel = 0; channel < 4; channel++) {
        const error = Math.abs(reference.pixels[pixel + channel] - actual.pixels[pixel + channel]);
        worst = Math.max(worst, error); if (error) differingBytes++;
      }
      maxError = Math.max(maxError, worst); if (worst > 12) over++;
    }
    assert.ok(over / (reference.width * reference.height) <= .02,
      `${reference.name}: ${over} pixels exceed existing WebGL tolerance (max ${maxError}); ${dir}/results.json`);
    return {checkpoint: reference.name, maxError, differingBytes, pixelsOverTolerance: over};
  });
  console.log(JSON.stringify({case: manualScopes.length ? 'program_postprocessing_manual_shadows' : 'program_postprocessing_shadows',
    status: 'pass', results, shadowRegions,
    rgbaBytes: source.frames.reduce((sum, frame) => sum + frame.pixels.length, 0), channelTolerance: 12, pixelBudget: .02,
    route: candidate.route, nativeDrawCalls: candidate.nativeDrawCalls, gpuErrors: 0, browserErrors: 0,
    browserVersion: candidate.browserVersion, sourcePin: pin}));
} finally { await new Promise(resolve => server.close(resolve)); }
