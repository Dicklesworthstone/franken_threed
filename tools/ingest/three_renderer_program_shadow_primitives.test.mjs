// Source WebGL points and wireframe casters through the public WebGPU facade.
// This recorder checks draw/buffer histories; the browser case checks pixels.
import test from 'node:test';
import assert from 'node:assert/strict';
import * as T from '../../upstream/three.js/build/three.module.js';
import {createWebGLRendererClass} from './three_renderer.mjs';
import {geometryDevice} from './fixtures/gpu_geometry_device.mjs';

async function fixture(t, object, pointLight = false, classOptions = {}) {
  const device = geometryDevice(); device.textures = []; device.features = new Set(['float32-filterable']);
  Object.assign(device.limits, {maxTextureDimension2D: 8192, maxTextureArrayLayers: 256});
  device.createTexture = descriptor => {
    const texture = {dimension: '2d', sampleCount: 1, mipLevelCount: 1, ...descriptor,
      width: descriptor.size.width ?? descriptor.size[0], height: descriptor.size.height ?? descriptor.size[1],
      depthOrArrayLayers: descriptor.size.depthOrArrayLayers ?? descriptor.size[2] ?? 1,
      createView(options = {}) { return {texture: this, ...options}; }, destroy() { this.destroyed = true; }};
    device.textures.push(texture); return texture;
  };
  device.createSampler = value => ({...value}); device.queue.writeTexture = () => {};
  device.createRenderPipeline = value => ({...value, getBindGroupLayout: () => ({})});
  let configuration;
  const canvas = {width: 32, height: 24, style: {}, getContext: () => ({
    configure(value) { configuration = value; }, unconfigure() {},
    getCurrentTexture() { return device.createTexture({size: [32, 24], format: configuration.format, usage: configuration.usage}); }
  })};
  const Renderer = createWebGLRendererClass(T, classOptions), renderer = new Renderer({canvas, device});
  renderer.shadowMap.enabled = true; renderer.shadowMap.type = T.BasicShadowMap;
  const scene = new T.Scene(), camera = new T.PerspectiveCamera(50, 4 / 3, .1, 20);
  camera.position.z = 4; object.castShadow = true; object.frustumCulled = false;
  const light = new (pointLight ? T.PointLight : T.DirectionalLight)();
  light.position.set(1, 2, 3); light.castShadow = true; light.shadow.mapSize.set(16, 8);
  scene.add(object, light); await renderer.init();
  t.after(() => { renderer.dispose(); light.shadow.dispose(); object.geometry.dispose();
    for (const material of Array.isArray(object.material) ? object.material : [object.material]) material.dispose();
    object.customDepthMaterial?.dispose(); object.customDistanceMaterial?.dispose(); });
  const render = async () => { renderer.render(scene, camera); await renderer.waitForGPU(); };
  const shadowDraws = () => device.submissions.flat(2).filter(pass => pass.desc.colorAttachments.length === 0).flatMap(pass => pass.draws);
  return {device, renderer, scene, camera, light, render, shadowDraws};
}

test('H4 shadow target precedes morph and DFG textures without private cameras or backdrop UUIDs', async t => {
  const geometry = new T.BoxGeometry();
  geometry.morphAttributes.position = [geometry.attributes.position.clone()];
  const object = new T.Mesh(geometry, new T.MeshStandardMaterial());
  object.receiveShadow = true;
  let shadows = 0;
  object.onBeforeShadow = () => { shadows++; };
  const f = await fixture(t, object, false, {visualPreset:'parity', surfaceLighting:true, maxDraws:32, maxBindings:32});
  f.device.limits.maxBindingsPerBindGroup = 1000;
  f.renderer.shadowMap.type = T.PCFShadowMap;
  f.scene.background = new T.Color(0x59472b);
  f.scene.fog = new T.Fog(f.scene.background, 3, 20);
  const floor = new T.Mesh(new T.PlaneGeometry(10,10), new T.MeshPhongMaterial());
  floor.rotation.x = -Math.PI/2; floor.position.y = -1; floor.receiveShadow = true;
  f.scene.add(floor);
  t.after(() => { floor.geometry.dispose(); floor.material.dispose(); });
  const marker = new T.Texture(), previous = Math.random;
  let calls = 0, first;
  Math.random = () => { calls++; return previous(); };
  try {
    f.renderer.clear(); await f.render();
    first = calls;
    f.renderer.clear(); await f.render();
  } finally { Math.random = previous; }
  const map = f.light.shadow.map;
  // A target constructs one texture and retains a clone. Then depth,
  // morph atlas and DFG each consume a texture and source pair.
  assert.deepEqual([map.texture.id-marker.id, map.depthTexture.id-marker.id, first, calls], [2,3,40,40]);
  assert.equal(shadows, 2);
  assert.equal(f.shadowDraws().length, 2);
  assert.ok(f.device.snapshots.flat().some(draw => draw.pipeline.fragment?.module.code.includes('airNoise')));
});

for (const Light of [T.DirectionalLight, T.SpotLight]) for (const type of [T.PCFShadowMap, T.BasicShadowMap])
test(`manual ${Light.name} before first update preserves r186 sampler behavior, type=${type}`, async t => {
  const subject = new T.Mesh(new T.BoxGeometry(), new T.MeshStandardMaterial());
  const f = await fixture(t, subject);
  f.scene.remove(f.light);
  const light = new Light(), marker = new T.Mesh(new T.PlaneGeometry(), new T.MeshBasicMaterial());
  light.position.set(0, 0, 3); light.castShadow = true; light.shadow.mapSize.set(64, 64);
  f.scene.add(light, light.target, marker);
  t.after(() => { marker.geometry.dispose(); marker.material.dispose(); light.shadow.dispose(); });
  const settings = f.renderer.shadowMap;
  settings.type = type; settings.autoUpdate = false;
  const frame = async () => {
    const first = f.device.submissions.length;
    await f.render();
    const indices = f.device.submissions.slice(first).flat(2).filter(pass => pass.desc.colorAttachments.length)
      .flatMap(pass => pass.draws).filter(draw => draw.index && draw.args[0]).map(draw => draw.args[0]);
    return [f.renderer.info.render.calls, f.renderer.info.render.triangles, indices.sort((a, b) => a - b)];
  };
  const cold = [2, 14, type === T.PCFShadowMap ? [6] : [6, 36]];
  assert.deepEqual(await frame(), cold, 'renderer frozen, lit mesh has receiveShadow=false');
  settings.autoUpdate = true; light.shadow.autoUpdate = false;
  assert.deepEqual(await frame(), cold, 'light frozen');
  light.shadow.needsUpdate = true;
  assert.deepEqual(await frame(), [3, 26, [6, 36]], 'first publication');
  assert.deepEqual(await frame(), [2, 14, [6, 36]], 'reuse published map');
  settings.enabled = false;
  assert.deepEqual(await frame(), [2, 14, [6, 36]], 'disabled');
  settings.enabled = true;
  assert.deepEqual(await frame(), [2, 14, [6, 36]], 'frozen after rebuilding the scene bridge');
  settings.enabled = false;
  await frame();
  const published = light.shadow;
  light.shadow = published.clone(); light.shadow.autoUpdate = false;
  t.after(() => published.dispose());
  settings.enabled = true;
  assert.deepEqual(await frame(), cold, 'replacement shadow has no prior publication');
});

test('disabling shadow updates keeps only previously compiled fixed receivers on their published map', async t => {
  const subject = new T.Mesh(new T.BoxGeometry(), new T.MeshStandardMaterial());
  subject.receiveShadow = true;
  const f = await fixture(t, subject), settings = f.renderer.shadowMap;
  settings.type = T.PCFShadowMap;
  const frame = async () => {
    const before = f.device.snapshots.length;
    await f.render();
    const colors = f.device.snapshots.slice(before).flat().filter(d => d.pipeline.fragment?.targets.length);
    return [f.shadowDraws().length, f.renderer.info.render.calls,
      colors.filter(d => d.pipeline.fragment.module.code.includes('fn projected_shadow(')).length];
  };
  assert.deepEqual(await frame(), [1, 2, 1]);
  const depth = f.device.submissions.flat(2).find(p => !p.desc.colorAttachments.length).desc.depthStencilAttachment.view.texture;
  settings.enabled = false; settings.needsUpdate = true; f.light.shadow.needsUpdate = true;
  f.camera.position.x = .5; f.camera.lookAt(0, 0, 0);
  assert.deepEqual(await frame(), [1, 1, 1], 'camera change reuses the material program');
  assert.ok(!depth.destroyed && settings.needsUpdate && f.light.shadow.needsUpdate);
  const added = new T.Mesh(subject.geometry, new T.MeshStandardMaterial());
  added.receiveShadow = true; f.scene.add(added);
  t.after(() => added.material.dispose());
  assert.deepEqual(await frame(), [1, 2, 1], 'the new material compiled without shadows');
  subject.material.needsUpdate = true;
  assert.deepEqual(await frame(), [1, 2, 0], 'a material update replaces the old program');
  settings.enabled = true; subject.material.needsUpdate = true;
  assert.deepEqual(await frame(), [2, 3, 1], 'one requested update, only the recompiled material receives it');
  assert.ok(!settings.needsUpdate && !f.light.shadow.needsUpdate);
  settings.enabled = false;
  const other = new T.PointLight();
  other.castShadow = true; f.scene.add(other);
  t.after(() => other.shadow.dispose());
  assert.deepEqual(await frame(), [2, 2, 0], 'changing light counts replaces the program while both maps are dormant');
  assert.equal(other.shadow.map, null);
});

test('program receivers keep the last shadow variant across disabled updates until recompilation', async t => {
  const subject = new T.Mesh(new T.BoxGeometry(), new T.MeshStandardMaterial());
  subject.receiveShadow = true;
  const variants = [];
  subject.material.onBeforeCompile = p => variants.push([p.shadowMapEnabled, p.shadowMapType]);
  let callbacks = 0;
  subject.onBeforeShadow = () => { callbacks++; };
  const f = await fixture(t, subject), settings = f.renderer.shadowMap;
  settings.type = T.PCFShadowMap;
  let depth;
  const frame = async () => {
    const before = f.device.snapshots.length;
    await f.render();
    depth ??= f.device.submissions.flat(2).find(p => !p.desc.colorAttachments.length).desc.depthStencilAttachment.view.texture;
    const colors = f.device.snapshots.slice(before).flat().filter(d => d.pipeline.fragment?.targets.length);
    return [callbacks, f.renderer.info.render.calls, colors.filter(d => [...d.groups.values()].some(({group}) =>
      group.entries.some(e => e.resource?.texture === depth))).length];
  };
  assert.deepEqual(await frame(), [1, 2, 1]);
  settings.enabled = false; settings.needsUpdate = true; f.light.shadow.needsUpdate = true;
  assert.deepEqual(await frame(), [1, 1, 1], 'reuse the last map without drawing casters');
  assert.ok(!depth.destroyed && settings.needsUpdate && f.light.shadow.needsUpdate);
  settings.type = T.BasicShadowMap;
  assert.deepEqual(await frame(), [1, 1, 1], 'changing the filter cannot reinterpret the published map');
  assert.deepEqual(variants, [[true, T.PCFShadowMap]]);
  settings.type = T.PCFShadowMap;
  const added = new T.Mesh(subject.geometry, subject.material.clone());
  added.receiveShadow = true; f.scene.add(added);
  t.after(() => added.material.dispose());
  assert.deepEqual(await frame(), [1, 2, 1], 'new material starts without shadow sampling');
  subject.material.needsUpdate = true;
  assert.deepEqual(await frame(), [1, 2, 0]);
  settings.enabled = true;
  assert.deepEqual(await frame(), [2, 3, 0], 'refresh the map without recompiling the receivers');
  assert.ok(!settings.needsUpdate && !f.light.shadow.needsUpdate);
  subject.material.needsUpdate = true;
  assert.deepEqual(await frame(), [3, 3, 1]);
  settings.enabled = false;
  f.scene.add(new T.PointLight());
  assert.deepEqual(await frame(), [3, 2, 0], 'light layout invalidates the old shadow variant');
});

test('forward Studio fits a depthless shadow receiver and drops stale reflections on edits', async t => {
  const subject = new T.Mesh(new T.BoxGeometry(),new T.MeshStandardMaterial());
  const f = await fixture(t,subject,false,{visualPreset:'studio',forwardStudio:true});
  const floor = new T.Mesh(new T.PlaneGeometry(8,12),new T.MeshPhongMaterial({depthWrite:false}));
  floor.receiveShadow = true;
  floor.rotation.x = -Math.PI/2;
  floor.position.y = -1;
  f.scene.add(floor);
  t.after(()=>{floor.geometry.dispose();floor.material.dispose();});
  const draw = async () => {
    await f.render();
    return f.renderer._dispatcher.entry(f.scene).bridge.lastRenderMetadata.contactCatcher;
  };
  const active = await draw();
  assert.equal(active?.length,16);
  assert.equal(active[3],1);
  assert.equal(active[4],.25);
  assert.ok(f.device.snapshots.flat().some(d=>d.pipeline.fragment?.module.code.includes('let matte =')));
  floor.material.depthWrite = true;
  assert.equal(await draw(),null);
  floor.material.depthWrite = false;
  floor.position.y = -2;
  assert.equal((await draw())[3],2);
  floor.geometry.setDrawRange(0,3);
  assert.equal(await draw(),null);
});

test('program materials follow the current projection when a shadow light changes layers or stops casting', async t => {
  const object = new T.Mesh(new T.BoxGeometry(), new T.MeshStandardMaterial());
  object.receiveShadow = true;
  const variants = [];
  object.material.onBeforeCompile = p => variants.push([p.numDirLights, p.shadowMapEnabled]);
  const f = await fixture(t, object, false, {visualPreset:'studio', forwardStudio:true});
  const draws = async () => {
    const before = f.shadowDraws().length;
    await f.render();
    return f.shadowDraws().length - before;
  };
  assert.equal(await draws(), 1);
  assert.deepEqual(variants.at(-1), [1, true]);
  f.light.layers.set(1);
  assert.equal(await draws(), 0);
  assert.deepEqual(variants.at(-1), [0, false]);
  f.camera.layers.enable(1);
  f.light.castShadow = false;
  assert.equal(await draws(), 0);
  assert.deepEqual(variants.at(-1), [1, false]);
  let callbacks = 0;
  object.onBeforeShadow = () => { callbacks++; };
  assert.equal(await draws(), 0);
  assert.equal(callbacks, 0);
  f.light.castShadow = true;
  assert.equal(await draws(), 1);
  assert.equal(callbacks, 1);
});

test('forward Studio uses both VSM moment filters for a single ordinary directional caster', async t => {
  const object = new T.Mesh(new T.BoxGeometry(), new T.MeshStandardMaterial());
  object.receiveShadow = true;
  const f = await fixture(t, object, false, {visualPreset:'studio', forwardStudio:true});
  f.renderer.shadowMap.type = T.VSMShadowMap;
  await f.render();
  assert.equal(f.light.shadow.map.texture.format, T.RGFormat);
  const moments = f.device.passes.filter(pass => pass.desc.colorAttachments[0]?.view.texture.format === 'rg16float');
  assert.equal(moments.length, 2);
  const samples = (draw, pass) => [...draw.groups.values()].some(({group}) =>
    group.entries.some(e => e.resource?.texture === pass.desc.colorAttachments[0].view.texture));
  assert.ok(samples(moments[1].draws[0], moments[0]));
  assert.ok(f.device.snapshots.flat().some(draw => samples(draw, moments[1])));
});

for (const pointLight of [false, true]) for (const indexed of [false, true])
test(`${pointLight ? 'point' : 'directional'} light retains ${indexed ? 'indexed' : 'nonindexed'} point shadow order and source hooks`, async t => {
  const geometry = new T.BufferGeometry();
  geometry.setAttribute('position', new T.Float32BufferAttribute([-1, 0, 0, -.5, 0, 0, 0, 0, 0, .5, 0, 0], 3));
  if (indexed) geometry.setIndex([3, 1, 2, 1]);
  geometry.setDrawRange(1, 3);
  const object = new T.Points(geometry, new T.PointsMaterial({size: 3}));
  const custom = new T.ShaderMaterial({vertexShader: 'void main(){ gl_PointSize=5.0; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0); }',
    fragmentShader: 'void main(){ if(gl_PointCoord.x<0.25) discard; gl_FragColor=vec4(1.0); }'});
  object[pointLight ? 'customDistanceMaterial' : 'customDepthMaterial'] = custom;
  const f = await fixture(t, object, pointLight), trace = [];
  object.onBeforeShadow = (renderer, caster, camera, shadowCamera, sourceGeometry, material) => {
    assert.equal(renderer, f.renderer); assert.equal(caster, object); assert.equal(camera, f.camera);
    assert.equal(sourceGeometry, geometry); assert.equal(material, custom); trace.push('before');
  };
  object.onAfterShadow = () => trace.push('after');
  await f.render();
  const faces = pointLight ? 6 : 1, perFace = indexed ? [[6, 2, 0, 1], [6, 1, 0, 1]] : [[6, 3, 0, 1]];
  const info = f.renderer.info.render;
  assert.deepEqual([info.calls, info.points, info.triangles], [faces + 1, (faces + 1) * 3, 0]);
  assert.deepEqual(f.shadowDraws().map(draw => draw.args), Array.from({length: faces}, () => perFace).flat());
  assert.deepEqual(trace, Array.from({length: faces}, () => ['before', 'after']).flat());
  for (const draw of f.shadowDraws()) {
    assert.equal(draw.pipeline.primitive.topology, 'triangle-list');
    assert.equal(draw.pipeline.primitive.cullMode, 'none');
    assert.match(draw.pipeline.vertex.module.code, /f3d_PointSize = 5\.0/);
    assert.match(draw.pipeline.fragment.module.code, /f3d_PointCoord/);
  }
});

for (const indexed of [false, true]) for (const instanced of [false, true])
test(`${indexed ? 'indexed' : 'nonindexed'} ${instanced ? 'instanced' : 'ordinary'} wireframe shadows retain edge ranges and source group callbacks`, async t => {
  const plane = new T.PlaneGeometry(), geometry = indexed ? plane : plane.toNonIndexed();
  if (!indexed) plane.dispose();
  geometry.clearGroups(); geometry.addGroup(0, 3, 0); geometry.addGroup(3, 3, 0); geometry.setDrawRange(1, 4);
  const material = new T.MeshBasicMaterial({wireframe: true, side: T.DoubleSide});
  const object = instanced ? new T.InstancedMesh(geometry, [material], 2) : new T.Mesh(geometry, [material]);
  if (instanced) object.setMatrixAt(1, new T.Matrix4().makeTranslation(.5, 0, 0));
  const f = await fixture(t, object), groups = [];
  object.onBeforeShadow = (_, __, ___, ____, sourceGeometry, depth, group) => {
    assert.equal(sourceGeometry, geometry); assert.equal(depth.wireframe, material.wireframe); groups.push(group);
  };
  await f.render();
  const draws = f.shadowDraws();
  assert.deepEqual(draws.map(draw => [draw.pipeline.primitive.topology, ...draw.args.slice(0, 3)]),
    [['line-list', 4, instanced ? 2 : 1, 2], ['line-list', 4, instanced ? 2 : 1, 6]]);
  assert.deepEqual(groups, geometry.groups);
  assert.equal(f.renderer.info.render.calls, 4);
  assert.equal(f.renderer.info.render.lines, instanced ? 16 : 8);
  const first = draws[0], data = new Uint16Array(first.index.buffer.data);
  assert.deepEqual([...data].slice(0, 12), indexed ? [0, 2, 2, 1, 1, 0, 2, 3, 3, 1, 1, 2] : [0, 1, 1, 2, 2, 0, 3, 4, 4, 5, 5, 3]);
  assert.equal(first.pipeline.primitive.cullMode, 'none');
  material.wireframe = false; material.needsUpdate = true;
  await f.render();
  assert.equal(f.shadowDraws().at(-1).pipeline.primitive.topology, 'triangle-list');
});

test('indexed point color and shadow passes retain original IDs and requested position uploads', async t => {
  const geometry = new T.BufferGeometry();
  geometry.setAttribute('position', new T.Float32BufferAttribute([-1, 0, 0, -.5, 0, 0, 0, 0, 0, .5, 0, 0], 3));
  geometry.setIndex([2, 0, 2, 1]);
  const object = new T.Points(geometry, new T.PointsMaterial({size: 3}));
  const f = await fixture(t, object), colorDraws = () => f.device.snapshots.flat().filter(draw =>
    draw.pipeline.fragment.targets.length === 1 && draw.pipeline.vertex.module.code.includes('f3d_PointSize'));
  await f.render();
  assert.deepEqual(colorDraws().map(draw => draw.args), [[6, 1, 0, 2], [6, 1, 0, 0], [6, 1, 0, 2], [6, 1, 0, 1]]);
  const initial = colorDraws()[0], original = [...geometry.attributes.position.array];
  const positions = draw => [...new Float32Array(draw.contents.get(draw.streams.get(0)).buffer)].slice(0, 12);
  assert.deepEqual(positions(initial), original);
  geometry.attributes.position.setX(1, .75); geometry.attributes.position.needsUpdate = true;
  await f.render();
  const updated = colorDraws().at(-1); assert.deepEqual(positions(updated), [...geometry.attributes.position.array]);
  assert.equal(updated.streams.get(0), initial.streams.get(0), 'position updates retain native storage');
  geometry.attributes.position.setX(1, -100); await f.render();
  assert.equal(positions(colorDraws().at(-1))[3], .75, 'unrequested CPU edits stay GPU-stale');
  assert.deepEqual(positions(initial), original, 'earlier submitted bytes remain independently observable');
});

for (const wireframe of [false, true]) test(`transmission and main draws read original groups after both hooks, wireframe=${wireframe}`, async t => {
  const geometry = new T.PlaneGeometry(), material = new T.MeshBasicMaterial({wireframe});
  geometry.addGroup(0, 3, 0); geometry.addGroup(3, Infinity, 0);
  const mesh = new T.Mesh(geometry, [material]), glass = new T.Mesh(new T.PlaneGeometry(),
    new T.MeshPhysicalMaterial({transmission: .6, thickness: .2}));
  const f = await fixture(t, mesh);
  f.renderer.shadowMap.enabled = false;
  f.scene.add(glass);
  t.after(() => { glass.geometry.dispose(); glass.material.dispose(); });
  const trace = [], first = geometry.groups[0];
  const record = (hook, group) => trace.push([hook, !!f.renderer.getRenderTarget(),
    geometry.groups.indexOf(group), group.start, group.count]);
  mesh.onBeforeRender = (r, s, c, g, m, group) => {
    record('before', group);
    if (group === first && r.getRenderTarget()) group.count = 0;
  };
  material.onBeforeRender = (r, s, c, g, o, group) => {
    record('material', group);
    if (group === first && !r.getRenderTarget()) group.start = 3;
  };
  mesh.onAfterRender = (r, s, c, g, m, group) => {
    record('after', group);
    if (group === first) { group.start = 0; group.count = 3; }
  };
  await f.render();
  assert.deepEqual(trace, [true, false].flatMap(replay => [
    ['before', replay, 0, 0, 3], ['material', replay, 0, 0, replay ? 0 : 3],
    ['after', replay, 0, replay ? 0 : 3, replay ? 0 : 3],
    ...['before', 'material', 'after'].map(hook => [hook, replay, 1, 3, Infinity]),
  ]));
  const {calls, lines, triangles} = f.renderer.info.render;
  assert.deepEqual([calls, lines, triangles], wireframe ? [5, 9, 2] : [5, 0, 5]);
  const n = wireframe ? 6 : 3;
  const draws = f.device.submissions.flat(2).flatMap(p => p.draws).filter(d => d.index && d.args[2] > 0);
  assert.deepEqual(draws.map(d => d.args.slice(0, 3)), [[n, 1, n], [n, 1, n], [n, 1, n]]);
});

for (const wireframe of [false, true]) test(`each transmission and camera draw retains its callback range, wireframe=${wireframe}`, async t => {
  const geometry = new T.PlaneGeometry(), material = new T.MeshBasicMaterial({wireframe});
  geometry.addGroup(0, 3, 0); geometry.addGroup(3, Infinity, 0);
  const mesh = new T.Mesh(geometry, [material]), glass = new T.Mesh(new T.PlaneGeometry(),
    new T.MeshPhysicalMaterial({transmission: .6, thickness: .2}));
  const f = await fixture(t, mesh);
  f.renderer.shadowMap.enabled = false; f.scene.add(glass);
  t.after(() => { glass.geometry.dispose(); glass.material.dispose(); });
  mesh.onBeforeRender = (r, s, c, g) => {
    if (r.getRenderTarget()) g.setDrawRange(3, 3);
  };
  material.onBeforeRender = (r, s, c, g, o, group) => {
    if (!r.getRenderTarget()) g.setDrawRange(group.start === 0 ? 9 : 0, 3);
  };
  for (const initial of [0, 9]) {
    geometry.setDrawRange(initial, Infinity);
    mesh.onAfterRender = (r, s, c, g) => g.setDrawRange(initial, Infinity);
    const before = f.device.submissions.length;
    await f.render();
    const {calls, lines, triangles} = f.renderer.info.render;
    // Two touching ranges count, one disjoint range does not. Only the
    // replay's second group and the final glass draw produce triangles.
    assert.deepEqual([calls, lines, triangles], wireframe ? [4, 3, 2] : [4, 0, 3]);
    const n = wireframe ? 6 : 3;
    const draws = f.device.submissions.slice(before).flat(2).flatMap(p => p.draws).filter(d => d.index && d.args[0]);
    assert.deepEqual(draws.map(d => d.args.slice(0, 3)), [[n, 1, n], [6, 1, 0]]);
    assert.deepEqual(geometry.drawRange, {start: initial, count: Infinity});
  }
});

test('point expansion reads the callback range before onAfterRender restores the index span', async t => {
  const geometry = new T.BufferGeometry();
  geometry.setAttribute('position', new T.Float32BufferAttribute([-1, 0, 0, -.5, 0, 0, 0, 0, 0, .5, 0, 0], 3));
  geometry.setIndex([3, 1, 2, 1]);
  const object = new T.Points(geometry, new T.PointsMaterial({size: 3}));
  const f = await fixture(t, object);
  f.renderer.shadowMap.enabled = false;
  object.onBeforeRender = () => geometry.setDrawRange(1, 2);
  object.onAfterRender = () => geometry.setDrawRange(0, Infinity);
  await f.render();
  assert.equal(f.renderer.info.render.points, 2);
  const draws = f.device.submissions.flat(2).flatMap(p => p.draws);
  assert.deepEqual(draws.map(d => d.args), [[6, 2, 0, 1]]);
});

test('shadow, VSM blur and transmission draws consume renderer-owned uniform allocations', async t => {
  const planners = [];
  const runtime = {WasmUniformPageAllocator: class {
    constructor(alignment) {
      this.alignment = Number(alignment); this.pages = []; this.freed = false; planners.push(this);
    }
    add_pages(capacities) { this.pages.push(...Array.from(capacities, size => ({size, used: this.alignment}))); }
    allocate(size) {
      assert.equal(this.freed, false);
      for (const [pageIndex, page] of this.pages.entries()) {
        const offset = Math.ceil(page.used / this.alignment) * this.alignment;
        if (offset + size > page.size) continue;
        page.used = offset + size; return Uint32Array.of(pageIndex, offset);
      }
      return new Uint32Array();
    }
    begin() { for (const page of this.pages) page.used = this.alignment; }
    free() { assert.equal(this.freed, false); this.freed = true; }
  }};
  const object = new T.Mesh(new T.PlaneGeometry(), new T.MeshPhysicalMaterial({transmission: .5, thickness: .1}));
  const f = await fixture(t, object, false, {maxDraws: 8, loadRustCore: async () => runtime});
  f.renderer.shadowMap.type = T.VSMShadowMap;
  const opaque = new T.Mesh(new T.PlaneGeometry(), new T.MeshBasicMaterial());
  opaque.position.z = -1; opaque.frustumCulled = false; f.scene.add(opaque);
  t.after(() => { opaque.geometry.dispose(); opaque.material.dispose(); });
  await f.render();
  // Two scene planes, one shadow caster, two VSM triangles and the opaque replay.
  assert.deepEqual([f.renderer.info.render.calls, f.renderer.info.render.triangles], [6, 10]);
  const draws = f.device.snapshots.flat();
  for (const label of ['f3d-program-shadows/program-uniforms', 'f3d-program-shadows/vsm/program-uniforms',
    'f3d-program-transmission/program-uniforms']) {
    const allocated = draws.flatMap(draw => [...draw.groups.values()].filter(({group}) =>
      group.entries?.some(entry => entry.resource?.buffer?.label === label)));
    assert.ok(allocated.length > 0, `${label} must submit an auxiliary draw`);
    assert.ok(allocated.every(({offsets}) => offsets[0] >= f.device.limits.minUniformBufferOffsetAlignment),
      `${label} must use the external planner's selected slice`);
  }
  assert.ok(planners.length >= 4, 'main, shadow, VSM and transmission pools keep separate planners');
  await f.renderer.dispose();
  assert.ok(planners.every(planner => planner.freed), 'renderer disposal releases every auxiliary planner once');
});
