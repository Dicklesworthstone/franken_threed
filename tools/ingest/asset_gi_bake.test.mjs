import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {attachDracoOcclusion, bakeMeshChannelAVertices, bakeDracoOcclusion, dracoOcclusion,
  hasDracoOcclusion, linkDracoOcclusion} from './asset_gi_bake.mjs';
import {prepareDracoOcclusion} from './draco_occlusion_build.mjs';
import {createGpuThreeScene} from './three_scene.mjs';
import {createThreeProgramSupport} from './three_program.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';

const root = process.env.F3D_THREE_ROOT ?? path.resolve('upstream/three.js');
const T = await import(pathToFileURL(path.join(root,'build/three.module.js')));
function channels() {
  // Two facing sheets separated by a narrow cavity, plus four open edges.
  const positions = new Float32Array([-1,-1,0, 1,-1,0, 1,1,0, -1,1,0, -1,-1,.25, 1,-1,.25, 1,1,.25, -1,1,.25]);
  const normals = new Float32Array([0,0,1, 0,0,1, 0,0,1, 0,0,1, 0,0,-1, 0,0,-1, 0,0,-1, 0,0,-1]);
  const indices = new Uint32Array([0,1,2, 0,2,3, 4,6,5, 4,7,6]);
  const uv = new Float32Array([0,0,1,0,1,1,0,1, 0,0,1,0,1,1,0,1]);
  return {positions,normals,indices,uv};
}

function fixture() {
  const {indices, positions, normals, uv} = channels();
  const geometry = new T.BufferGeometry().setIndex(new T.BufferAttribute(indices, 1))
    .setAttribute('position', new T.BufferAttribute(positions, 3))
    .setAttribute('normal', new T.BufferAttribute(normals, 3))
    .setAttribute('uv', new T.BufferAttribute(uv, 2));
  const sha = createHash('sha256').update(indices).update(positions).update(normals).update(uv).digest('base64');
  const data = bakeDracoOcclusion(positions, normals, indices);
  return {geometry, table: {'8/12': {[sha]: Buffer.from(data).toString('base64')}}};
}

test('stackless traversal preserves full pre-change F3GI payloads and the standalone red channel', () => {
  // Hashes from the original exhaustive triangle scan at ae8848c1.
  for (const [preset, expected] of [
    ['studio', 'a39f5914b161e97a23175cb973776b331c7bea79637fd23881b2e33db21fa3ad'],
    ['cinematic', '4ec2bdf828b65b4c12a57072924a47160c38628dbc049d5c81fbf1fde1db5e62'],
  ]) {
    const input = channels(), packed = bakeMeshChannelAVertices({...input, preset});
    assert.equal(createHash('sha256').update(packed).digest('hex'), expected);
    if (preset === 'studio') assert.deepEqual(bakeDracoOcclusion(input.positions, input.normals, input.indices),
      packed.slice(40).filter((_, i) => i % 4 === 0));
  }
  assert.equal(bakeMeshChannelAVertices({...channels(), preset:'parity'}), null);
});

test('pinned Draco build cooks all four Ferrari tires and leaves the authored lamp alone', async () => {
  const asset = name => [name, {source:fs.readFileSync(path.join(root, 'examples/models/gltf', name))}];
  const car = asset('ferrari.glb'), before = Buffer.from(car[1].source);
  const table = await prepareDracoOcclusion([car]);
  const tires = Object.values(table['1000/3600']);
  assert.equal(tires.length, 4);
  for (const stream of tires) {
    const bytes = Buffer.from(stream,'base64');
    assert.equal(bytes.length,1000);
    assert.ok(Math.min(...bytes) < 128 && Math.max(...bytes) === 255);
  }
  assert.deepEqual(before, car[1].source);
  assert.deepEqual(await prepareDracoOcclusion([asset('IridescenceLamp.glb')]), {});
});

test('same-sized replacements, missing UVs and reordered faces cannot inherit a bake', async () => {
  for (const edit of [g=>g.deleteAttribute('uv'), g=>g.attributes.uv.setX(1,.5),
      g=>g.attributes.normal.setY(1,.7), g=>g.attributes.position.setZ(0,.3), g=>g.index.array.reverse()]) {
    const {geometry, table} = fixture();
    edit(geometry);
    assert.equal(await attachDracoOcclusion(geometry, table), geometry);
    assert.equal(dracoOcclusion(geometry), null);
  }
});

test('private upload views verify their own contents and retire with the source', async () => {
  const {geometry,table} = fixture(), before = geometry.toJSON();
  await attachDracoOcclusion(geometry,table);
  const mesh = new T.Mesh(geometry), view = geometry.clone();
  assert.deepEqual(geometry.toJSON(), before);
  assert.equal(dracoOcclusion(view),null);
  linkDracoOcclusion(view,geometry);
  const bake = dracoOcclusion(view);
  assert.equal(bake,dracoOcclusion(geometry));
  view.index.array.reverse();
  assert.equal(dracoOcclusion(view), null);
  mesh.rotation.y = .83;
  mesh.scale.setScalar(2);
  mesh.updateMatrixWorld();
  const active = () => bake.active(mesh,mesh.matrixWorld.elements);
  assert.ok(active());
  mesh.matrixWorld.elements[4] += .1;
  assert.ok(!active());
  mesh.updateMatrixWorld(true);
  assert.equal(bake.active({isSkinnedMesh:true},mesh.matrixWorld.elements),false);
  assert.equal(bake.active({isInstancedMesh:true},mesh.matrixWorld.elements),false);
  geometry.dispose();
  assert.ok(!active());
  assert.equal(hasDracoOcclusion(view),false);
});

test('post-load morph, skin, range, attribute, topology and upload edits disarm the stream', async () => {
  for (const edit of [g=>g.morphAttributes.position=[g.attributes.position.clone()],
      g=>g.setAttribute('skinIndex',g.attributes.position), g=>g.setDrawRange(0,6),
      g=>g.attributes.position.setUsage(T.DynamicDrawUsage), g=>g.index.needsUpdate=true,
      g=>g.attributes.uv.needsUpdate=true, g=>g.attributes.normal.needsUpdate=true,
      g=>g.setAttribute('position',g.attributes.position.clone()), g=>g.setIndex(g.index.clone())]) {
    const {geometry,table} = fixture();
    await attachDracoOcclusion(geometry,table);
    assert.ok(hasDracoOcclusion(geometry));
    edit(geometry);
    assert.equal(hasDracoOcclusion(geometry),false);
  }
});

test('forward Studio binds the extra scalar after original streams and gates it per use', async () => {
  const {geometry,table} = fixture();
  await attachDracoOcclusion(geometry,table);
  const d = geometryDevice(), scene = new T.Scene(), camera = new T.PerspectiveCamera(45,1,.1,10);
  camera.position.z = 4;
  const mesh = new T.Mesh(geometry,new T.MeshStandardMaterial());
  scene.add(mesh,new T.AmbientLight(0xffffff,1));
  const bridge = await createGpuThreeScene(d, scene, {three:T, renderer:{maxDraws:4, visualQuality:{forwardStudio:true}}});
  try {
    for (const scale of [1,2,1]) {
      mesh.scale.x=scale;
      bridge.render(camera,{colorView:{},depthView:{}});
      const [draw] = d.snapshots.at(-1);
      assert.equal(draw.streams.size,4);
      const data = draw.contents.get(draw.streams.get(3));
      assert.deepEqual(new Float32Array(data.buffer),dracoOcclusion(geometry).data);
      const uniforms = draw.contents.get(draw.groups.get(0).group.entries[0].resource.buffer);
      assert.equal(new Float32Array(uniforms.buffer)[51],scale===1?1:0);
    }
    geometry.attributes.position.needsUpdate = true;
    await bridge.prepare();
    bridge.render(camera,{colorView:{},depthView:{}});
    assert.equal(d.snapshots.at(-1)[0].streams.size,3);
  } finally {bridge.dispose();}
});

test('main and transmission programs agree on the private stream without polluting stock program cache', () => {
  const support = createThreeProgramSupport({three:T,state:()=>({toneMapping:T.NoToneMapping,
    outputColorSpace:T.LinearSRGBColorSpace,forwardStudio:true})});
  const m = new T.MeshStandardMaterial(), o = new T.Mesh(fixture().geometry,m);
  try {
    support.setLights([new T.PointLight()]);
    assert.equal(support.compile(m,o,{vertexAo:true}),support.compile(m,o));
    support.setLights([new T.AmbientLight()]);
    for (const renderTarget of [true,false]) {
      const plain = support.compile(m,o,{renderTarget});
      const enhanced = support.compile(m,o,{renderTarget,vertexAo:true});
      assert.notEqual(enhanced.key,plain.key);
      assert.ok(enhanced.program.reflection.attributes.some(a=>a.name==='f3dAssetAo'));
      assert.ok(enhanced.program.reflection.uniforms.some(u=>u.name==='f3dAoStrength'));
      assert.equal(support.compile(m,o,{renderTarget}),plain);
    }
  } finally {support.dispose();}
});
