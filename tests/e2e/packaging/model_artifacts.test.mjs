import assert from 'node:assert/strict';
import {spawnSync} from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import {fileURLToPath, pathToFileURL} from 'node:url';
import {AnimationMixer, Vector3} from '../../../upstream/three.js/build/three.module.js';
import {GLTFLoader} from '../../../upstream/three.js/examples/jsm/loaders/GLTFLoader.js';
import {loadGltfAsset} from '../../../tools/ingest/gltf_asset.mjs';
import {createCpuGltfAnimationModel} from '../../../tools/ingest/animation_model.mjs';

const cli = fileURLToPath(new URL('../../../tools/ingest/cli.mjs', import.meta.url));
const horse = fileURLToPath(new URL('../../../upstream/three.js/examples/models/gltf/Horse.glb', import.meta.url));
const source = () => Uint8Array.from(fs.readFileSync(horse)).buffer;
function build(...args) {
  const result = spawnSync(process.execPath, [cli, ...args], {encoding: 'utf8', timeout: 30_000});
  assert.ifError(result.error);
  assert.equal(result.status, 0, result.stderr);
}

test('exported horse follows the original animated mesh after seeking and reloading', async t => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-horse-'));
  const out = path.join(dir, 'player');
  build('--entry', horse, '--build-animation', out);
  const {createPlayer} = await import(pathToFileURL(path.join(out, 'animation.mjs')));
  const player = createPlayer();
  t.after(() => player.dispose());
  const asset = await loadGltfAsset(source());
  const model = createCpuGltfAnimationModel(asset.json, asset.buffers, {exporting: true});
  t.after(() => model.dispose());
  const loader = new GLTFLoader(), original = await loader.parseAsync(source(), '');
  const mesh = original.scene.children[0], mixer = new AnimationMixer(original.scene);
  mixer.clipAction(original.animations[0]).play();
  const expected = new Vector3(), actual = new Vector3();
  for (const time of [0, 0.35, 0.15]) {
    mixer.setTime(time);
    original.scene.updateMatrixWorld(true);
    player.sample(time);
    model.sample(time);
    assert.deepEqual(player.morphWeights, model.pose.morphWeights);
    const pose = await loader.parseAsync(await model.exportPoseGLB(), '');
    pose.scene.updateMatrixWorld(true);
    const baked = pose.scene.children[0];
    assert.equal(baked.material.type, mesh.material.type);
    assert.equal(baked.material.vertexColors, true);
    assert.equal(baked.material.roughness, mesh.material.roughness);
    assert.equal(baked.material.metalness, mesh.material.metalness);
    assert.equal(mesh.geometry.index.count, 2952);
    assert.equal(baked.geometry.attributes.position.count, mesh.geometry.index.count);
    for (let i = 0; i < mesh.geometry.index.count; i++) {
      const vertex = mesh.geometry.index.getX(i);
      mesh.getVertexPosition(vertex, expected).applyMatrix4(mesh.matrixWorld);
      baked.getVertexPosition(i, actual).applyMatrix4(baked.matrixWorld);
      // Exported world positions are Float32. Allow two ulps at the asset's scale.
      assert.ok(actual.distanceTo(expected) < 0.00004, `pose ${time}s, triangle corner ${i}: ${actual.toArray()} vs ${expected.toArray()}`);
      assert.ok(actual.fromBufferAttribute(baked.geometry.attributes.color, i)
        .equals(expected.fromBufferAttribute(mesh.geometry.attributes.color, vertex)), `color at corner ${i}`);
    }
  }
  player.dispose();
  assert.throws(() => player.sample(0), /disposed/i);
});

test('compiled morph updates run in Wasm and retain ordinary array behavior', async t => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'f3d-morph-'));
  const input = path.join(dir, 'morph.mjs'), out = path.join(dir, 'compiled');
  fs.writeFileSync(input, `export function morph(position, delta, weight) {
    for (let i = 0; i < position.length; i++) position[i] += delta[i] * weight;
  }`, {flag: 'wx'});
  build('--entry', input, '--build-kernel', out, '--parameter-types', 'f64[],f64[],f64');
  const {createKernel} = await import(pathToFileURL(path.join(out, 'kernel.mjs')));
  const kernel = createKernel();
  t.after(() => kernel.dispose());
  const {scene} = await new GLTFLoader().parseAsync(source(), '');
  const {attributes, morphAttributes} = scene.children[0].geometry;
  const vertices = Float64Array.from(attributes.position.array);
  // The first target is the neutral pose.
  const delta = Float64Array.from(morphAttributes.position[1].array);
  const expected = vertices.slice();
  assert.equal(vertices.length, 796 * 3);
  assert.ok(delta.some(value => value !== 0));
  for (const weight of [0.25, 0.5, -0.125]) {
    kernel.run(vertices, delta, weight);
    for (let i = 0; i < expected.length; i++) expected[i] += delta[i] * weight;
    assert.deepEqual(vertices, expected);
  }
  assert.equal(kernel.diagnostics.wasmCalls, 3);
  const plain = Array.from(vertices);
  kernel.run(plain, delta, -0.25);
  assert.deepEqual(plain, Array.from(expected, (x, i) => x - delta[i] * 0.25));
  assert.equal(kernel.diagnostics.fallbackCalls, 1);
  assert.equal(kernel.diagnostics.wasmCalls, 3);
});
