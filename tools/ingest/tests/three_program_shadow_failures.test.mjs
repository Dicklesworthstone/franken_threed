/** Actual source shadow programs with the existing command recorder. Reported
 * GPU failures must settle preparation even if another device promise stalls. */
import test from 'node:test';
import assert from 'node:assert/strict';
import * as T from '../../../upstream/three.js/build/three.module.js';
import {createThreeProgramShadows} from '../three_program_shadows.mjs';
import {createThreeProgramSupport} from '../three_program.mjs';
import {geometryDevice} from '../fixtures/gpu_geometry_device.mjs';
import {device as textureDevice} from './volume_texture_test_fixture.mjs';

function deferred() {
  let resolve, reject;
  const promise = new Promise((yes, no) => { resolve = yes; reject = no; });
  return {promise, resolve, reject};
}

async function within(promise) {
  let timer;
  try {
    return await Promise.race([promise, new Promise((_, reject) => {
      timer = setTimeout(() => reject(new Error('shadow preparation did not settle')), 500);
    })]);
  } finally { clearTimeout(timer); }
}

function fixture(t) {
  const device = geometryDevice(), textures = textureDevice();
  Object.assign(device.limits, textures.limits);
  Object.assign(device, {features: textures.features, textures: textures.textures,
    createTexture: textures.createTexture, createSampler: textures.createSampler});
  const scene = new T.Scene(), camera = new T.PerspectiveCamera(50, 1, .1, 20);
  camera.position.z = 4; camera.updateMatrixWorld();
  const mesh = new T.Mesh(new T.PlaneGeometry(), new T.MeshBasicMaterial());
  mesh.castShadow = true; mesh.frustumCulled = false;
  const light = new T.DirectionalLight();
  light.position.z = 3; light.castShadow = true; light.shadow.mapSize.set(8, 8);
  scene.add(mesh, light); scene.updateMatrixWorld();
  const support = createThreeProgramSupport({three: T,
    state: () => ({toneMapping: T.NoToneMapping, outputColorSpace: T.LinearSRGBColorSpace})});
  const owner = createThreeProgramShadows({three: T, device, support,
    bindingOf: () => assert.fail('unexpected source sampler')});
  const settings = {enabled: true, autoUpdate: true, needsUpdate: false, type: T.PCFShadowMap};
  t.after(() => {
    owner.dispose(); support.dispose(); mesh.geometry.dispose(); mesh.material.dispose(); light.dispose();
    assert.ok(device.buffers.every(buffer => buffer.destroyed));
    assert.ok(device.textures.every(texture => texture.destroyed));
  });
  return {device, owner, light, scene, camera, settings,
    prepare: () => owner.prepare([light], scene, camera, settings, null),
    render: () => owner.render([light], scene, camera, settings, null)()};
}

for (const stage of ['uniform allocation', 'pipeline creation'])
for (const errorIndex of [0, 1])
test(`${stage}: shadow scope ${errorIndex} failure rejects despite stalled sibling work`, async t => {
  const f = fixture(t), sibling = deferred(), pipelines = deferred();
  let armed = false, remaining = 0, pops = 0;
  const arm = () => { if (!armed) { armed = true; remaining = 2; } };
  const allocate = f.device.createBuffer, compile = f.device.createRenderPipelineAsync;
  f.device.createBuffer = descriptor => {
    if (stage === 'uniform allocation' && descriptor.label?.endsWith('/program-uniforms')) arm();
    return allocate(descriptor);
  };
  f.device.createRenderPipelineAsync = descriptor => {
    if (stage === 'pipeline creation') { arm(); return pipelines.promise; }
    return compile(descriptor);
  };
  const pop = f.device.popErrorScope;
  f.device.popErrorScope = () => {
    const clean = pop();
    if (!remaining) return clean;
    const index = 2 - remaining--; pops++;
    return index === errorIndex ? Promise.resolve({message: 'reported shadow device error'}) : sibling.promise;
  };
  await assert.rejects(within(f.prepare()), {code: 'THREE_PROGRAM_SHADOW_DEVICE',
    message: 'THREE_PROGRAM_SHADOW_DEVICE: reported shadow device error'});
  assert.equal(pops, 2, 'both device scopes close synchronously');
  assert.equal(f.device.scopes.length, 0);
  assert.equal(f.device.submissions.length, 0, 'failed preparation cannot submit a caster');
  if (stage === 'uniform allocation')
    assert.ok(f.device.buffers.filter(buffer => buffer.label?.endsWith('/program-uniforms'))
      .every(buffer => buffer.destroyed), 'failed private uniform growth releases its reservation');

  // Every issued promise remains observed after the first error wins.
  sibling.reject(new Error('late sibling rejection'));
  if (stage === 'pipeline creation') pipelines.reject(new Error('late pipeline rejection'));
  await new Promise(resolve => setImmediate(resolve));

  f.device.createRenderPipelineAsync = compile;
  await within(f.prepare()); f.render();
  assert.ok(f.device.snapshots.flat().length > 0, 'failed preparation did not publish a poisoned cache entry');
});

test('successful shadow preparation still waits for both scope results before publishing', async t => {
  const f = fixture(t), first = deferred(), second = deferred();
  const compile = f.device.createRenderPipelineAsync, pop = f.device.popErrorScope;
  let armed = false, remaining = 0;
  f.device.createRenderPipelineAsync = descriptor => {
    if (!armed) { armed = true; remaining = 2; }
    return compile(descriptor);
  };
  f.device.popErrorScope = () => {
    const clean = pop();
    return remaining ? [first.promise, second.promise][2 - remaining--] : clean;
  };
  let complete = false;
  const ready = f.prepare().then(() => { complete = true; });
  await new Promise(resolve => setImmediate(resolve));
  assert.equal(armed, true); assert.equal(complete, false);
  first.resolve(null); await new Promise(resolve => setImmediate(resolve));
  assert.equal(complete, false, 'one successful scope does not admit the program');
  second.resolve(null); await within(ready); f.render();
  assert.ok(f.device.snapshots.flat().length > 0);
});

test('a synchronous shadow pipeline exception is preserved while both scopes are pending', async t => {
  const f = fixture(t), first = deferred(), second = deferred(), error = new Error('pipeline creation threw');
  const pop = f.device.popErrorScope;
  let remaining = 0;
  f.device.createRenderPipelineAsync = () => { remaining = 2; throw error; };
  f.device.popErrorScope = () => {
    const clean = pop();
    return remaining ? [first.promise, second.promise][2 - remaining--] : clean;
  };
  await assert.rejects(within(f.prepare()), caught => caught === error);
  assert.equal(f.device.scopes.length, 0);
  assert.equal(f.device.submissions.length, 0);
  first.reject(new Error('late validation rejection')); second.resolve({message: 'late scope error'});
  await new Promise(resolve => setImmediate(resolve));
});
