import assert from 'node:assert/strict';
import test from 'node:test';
import {canRecycleNodeBindings, createAnimationRenderBundleCache, encodeAnimationDraws} from './animation_render_bundles.mjs';
import {createThreeBackendOperations} from './three_backend_operations.mjs';

// Models bundle isolation and records actual host encoding calls. It is NOT a
// native GPU implementation or shader/pixel oracle.
export function bundleDevice() {
  const device = {encoders: [], calls: 0, pipelines: 0, bindings: [], vertexBinds: 0, indexBinds: 0};
  function encoder(target) {
    let pipeline, index = null;
    const groups = new Map(), vertices = new Map();
    function draw(indexed, args) {
      device.calls++;
      assert.ok(pipeline && groups.has(0) && vertices.has(0), 'all required state was rebound');
      if (indexed) assert.ok(index, 'index rebound');
      target.draws.push({pipeline, groups: new Map(groups), vertices: new Map(vertices), index, indexed, args});
    }
    return {
      setPipeline(value) { device.pipelines++; pipeline = value; },
      setBindGroup(slot, group, offsets = []) {
        device.bindings.push(slot);
        groups.set(slot, {group, offsets: [...offsets]});
      },
      setVertexBuffer(slot, buffer) { device.vertexBinds++; vertices.set(slot, buffer); },
      setIndexBuffer(buffer, format) { device.indexBinds++; index = {buffer, format}; },
      draw(...args) { draw(false, args); }, drawIndexed(...args) { draw(true, args); },
      executeBundles(bundles) {
        if (device.executeError) throw device.executeError;
        target.executions.push(bundles);
        for (const bundle of bundles) target.draws.push(...bundle.draws);
        pipeline = undefined; index = null; groups.clear(); vertices.clear();
      },
      finish() { if (device.finishError) throw device.finishError; return target; },
    };
  }
  device.createRenderBundleEncoder = descriptor => {
    if (device.createError) throw device.createError;
    const record = {descriptor, draws: []}; device.encoders.push(record); return encoder(record);
  };
  device.pass = () => {
    const record = {draws: [], executions: []}; return {...encoder(record), record};
  };
  return device;
}
const draw = (overrides = {}) => ({pipeline: {}, first: 0, count: 3,
  vertexBuffers: [{}], indexBuffer: null, indexFormat: null,
  record: {surfaceBuffer: null, textureGroup: null, lit: false, alphaMode: 'OPAQUE'}, ...overrides});
const parameters = () => ({format: 'rgba8unorm', depthFormat: 'depth32float', sampleCount: 1,
  bindGroup: {}, stride: 256, instancing: false});

test('per-draw light groups break instance runs and stay in the bundle key', () => {
  const d = bundleDevice(), params = {...parameters(), instancing: true};
  const cache = createAnimationRenderBundleCache(d, params);
  const first = draw({lightGroup: {}});
  first.record.lit = true;
  const second = {...first, lightGroup: {}};
  const fallback = {};
  for (const group of [second.lightGroup, second.lightGroup, {}, first.lightGroup]) {
    second.lightGroup = group;
    const pass = d.pass();
    cache.execute(pass, [first, second], 2, fallback);
    const draws = pass.record.draws;
    assert.equal(draws[0].groups.get(1).group, first.lightGroup);
    assert.equal(draws.at(-1).groups.get(1).group, group);
    assert.equal(draws.length, group === first.lightGroup ? 1 : 2);
  }
  assert.equal(d.encoders.length, 3);
  cache.dispose();
});

test('a changed interior instance ordinal invalidates the recorded bundle even with shared scratch',()=>{
  for(const indexed of [true,false])for(const reuse of [true,false]){
    const d=bundleDevice(),cache=createAnimationRenderBundleCache(d,parameters());
    const command=draw({instanceCount:832,instanceBindGroup:{},instanceSpans:[0,64,320,64,768,64],
      ...(indexed?{indexBuffer:{},indexFormat:'uint16'}:{})});
    for(const middle of [320,448,448,320]){
      if(!reuse)command.instanceSpans=command.instanceSpans.slice();
      command.instanceSpans[2]=middle;
      const pass=d.pass();
      cache.execute(pass,[command],1,null);
      assert.deepEqual(pass.record.draws.map(d=>d.args.at(-1)),[0,middle,768]);
    }
    assert.equal(d.encoders.length,2);
    assert.equal(cache.diagnostics.reuses,2);
    cache.dispose();
  }
});

for (const instancing of [false, true])
test(`only unchanged fixed state is shared within a span (instancing=${instancing})`, () => {
  const device = bundleDevice(), pass = device.pass(), lightGroup = {}, pipeline = {}, textureGroup = {};
  const config = {...parameters(), lightGroup, instancing};
  const record = {lit: true, textureGroup};
  const commands = [draw({pipeline, record}), draw({pipeline, record}),
    draw({pipeline, record: {lit: true, textureGroup: {}}}), draw({record})];
  const cache = createAnimationRenderBundleCache(device, config);
  for (const bundled of [false, true]) {
    device.bindings.length = device.pipelines = 0;
    const calls = bundled ? cache.execute(pass, commands, 4, lightGroup) : encodeAnimationDraws(pass, commands, 4, config);
    assert.equal(calls, 4);
    assert.equal(device.pipelines, 2);
    assert.deepEqual(device.bindings, instancing ? [0,1,2,1,0,1,2] : [0,1,2,0,0,1,0,1,2]);
    for (const [i, actual] of pass.record.draws.slice(-4).entries()) {
      assert.equal(actual.pipeline, commands[i].pipeline);
      assert.equal(actual.vertices.get(0), commands[i].vertexBuffers[0]);
      assert.equal(actual.groups.get(1).group, commands[i].record.textureGroup);
      assert.equal(actual.groups.get(2).group, lightGroup);
      assert.deepEqual(actual.groups.get(0).offsets, instancing ? [] : [256 * i]);
      assert.equal(actual.args[3], instancing ? i : 0);
    }
  }
});

test('adjacent program draws keep per-use offsets across shared textures, point runs and changed indices', () => {
  const device = bundleDevice(), pass = device.pass(), group = {}, replacement = {};
  const first = draw({record: {textureGroup: {}}, program: {group, offset: 0},
    instanceCount: 1, indexBuffer: {}, indexFormat: 'uint16'});
  const next = {...first, program: {group, offset: 256}};
  const points = {...first, record: {textureGroup: {}}, program: {group, offset: 512, pointRuns: [7,2,11,1]},
    indexBuffer: replacement, indexFormat: 'uint32'};
  const changed = {...points, program: {group, offset: 768}};
  const tail = {...changed, program: {group: {}, offset: 0}, vertexBuffers: [{}], indexFormat: 'uint16'};
  const commands = [first, next, points, changed, tail];
  assert.equal(encodeAnimationDraws(pass, commands, commands.length, parameters()), 6);
  const draws = pass.record.draws;
  assert.deepEqual(draws.map(d => d.groups.get(0).offsets[0]), [0,256,512,512,768,0]);
  assert.equal(draws[5].groups.get(0).group, tail.program.group);
  assert.deepEqual(draws.slice(2,4).map(d => d.args), [[6,2,0,7],[6,1,0,11]]);
  assert.equal(draws[4].index.buffer, replacement);
  assert.equal(draws[5].index.format, 'uint16');
  assert.equal(draws[5].vertices.get(0), tail.vertexBuffers[0]);
  assert.equal(draws[5].groups.get(1).group, points.record.textureGroup);
  assert.deepEqual([device.pipelines,device.vertexBinds,device.indexBinds], [1,2,3]);
  assert.deepEqual(device.bindings, [0,1,0,0,1,0,0]);
  pass.executeBundles([]);
  encodeAnimationDraws(pass, [tail], 1, parameters());
  assert.deepEqual([device.pipelines,device.vertexBinds,device.indexBinds], [2,3,4]);
});

test('native offsets, texture slot changes and program draws interrupt fixed binding reuse', () => {
  const device = bundleDevice(), pass = device.pass(), pipeline = {}, config = {...parameters(), instancing: true, lightGroup: {}};
  const fixed = draw({pipeline, record: {lit: true, textureGroup: {}}});
  const native = draw({pipeline, record: {lit: true}, instanceCount: 2, instanceBindGroup: {}});
  const program = draw({pipeline, program: {group: {}, offset: 512}, instanceCount: 1});
  const commands = [fixed, native, native, fixed, program, fixed];
  assert.equal(encodeAnimationDraws(pass, commands, commands.length, config), 6);
  const actual = pass.record.draws;
  for (const i of [1,2]) {
    assert.equal(actual[i].groups.get(0).group, native.instanceBindGroup);
    assert.deepEqual(actual[i].groups.get(0).offsets, [i * 256]);
    assert.equal(actual[i].groups.get(1).group, config.lightGroup);
  }
  assert.equal(actual[4].groups.get(0).group, program.program.group);
  for (const i of [0,3,5]) {
    assert.equal(actual[i].groups.get(0).group, config.bindGroup);
    assert.equal(actual[i].groups.get(1).group, fixed.record.textureGroup);
    assert.equal(actual[i].groups.get(2).group, config.lightGroup);
  }
});

test('late draw observers can clear pass state without contaminating the next draw', () => {
  const device = bundleDevice(), pass = device.pass(), pipeline = {};
  const backend = createThreeBackendOperations({info: {frame: 1}, inspector: {}});
  const config = {...parameters(), operations: backend._capture({})};
  const commands = [0,1,2,3].map(object => draw({pipeline, source: {object}}));
  const original = backend.draw, observed = [];
  backend.draw = function (object, encoder, ...args) {
    observed.push(object.object);
    const calls = original.call(this, object, encoder, ...args);
    encoder.executeBundles([]);
    if (object.object === 1) this.draw = original;
    return calls;
  };
  assert.equal(encodeAnimationDraws(pass, commands, 4, config), 4);
  assert.deepEqual(observed, [0,1]);
  assert.equal(device.pipelines, 3);
  assert.deepEqual(pass.record.draws.map(d => d.groups.get(0).offsets), [[0],[256],[512],[768]]);
});

test('reuses structural commands without capturing changing buffer contents or versions', () => {
  const device = bundleDevice(), cache = createAnimationRenderBundleCache(device, parameters()),
    commands = [draw(), draw()], pass = device.pass();
  assert.equal(cache.execute(pass, commands, 2), 2);
  for (let frame = 0; frame < 12; frame++) {
    commands[0].vertexBuffers[0].contents = frame;
    commands[0].record.version = frame;
    cache.execute(pass, commands, 2);
  }
  assert.equal(device.encoders.length, 1); assert.equal(device.calls, 2);
  assert.deepEqual(cache.diagnostics, {builds:1,reuses:12,executions:13,evictions:0,encodedDrawCalls:2,
    cachedBundles:1,cachedDraws:2,maxBundles:4,maxDraws:1024});
  assert.equal(pass.record.draws.length, 26);
});

for (const property of ['pipeline','first','count','vertex','extraVertex','indexBuffer','indexFormat','surfaceBuffer','textureGroup','lightGroup','lit','blend'])
test(`recorded dependency ${property} invalidates a bundle`, () => {
  const device = bundleDevice(), cache = createAnimationRenderBundleCache(device, parameters()), command = draw();
  command.record.lit = true;
  const pass = device.pass(), light = {};
  cache.execute(pass, [command], 1, light);
  const old = pass.record.executions[0][0];
  let nextLight = light;
  if (['pipeline','indexBuffer','indexFormat'].includes(property)) command[property] = property === 'indexFormat' ? 'uint32' : {};
  else if (['first','count'].includes(property)) command[property]++;
  else if (property === 'vertex') command.vertexBuffers[0] = {};
  else if (property === 'extraVertex') command.vertexBuffers.push({});
  else if (property === 'lightGroup') nextLight = {};
  else if (property === 'lit') command.record.lit = false;
  else if (property === 'blend') command.record.alphaMode = 'BLEND';
  else command.record[property] = {};
  cache.execute(pass, [command], 1, nextLight);
  assert.equal(cache.diagnostics.builds, 2);
  assert.notEqual(pass.record.executions[1][0], old);
});

test('ordering, list length and arena offsets are part of the recorded schedule', () => {
  const device = bundleDevice(), config = parameters(), cache = createAnimationRenderBundleCache(device, config),
    a = draw(), b = draw(), pass = device.pass();
  cache.execute(pass, [a,b], 2); cache.execute(pass, [b,a], 2); cache.execute(pass, [a], 1);
  assert.equal(cache.diagnostics.builds, 3);
  assert.deepEqual(pass.record.draws[0].groups.get(0).offsets, [0]);
  assert.deepEqual(pass.record.draws[1].groups.get(0).offsets, [256]);
  // Reused objects are copied: later mutations do not silently alter an old key.
  a.count=6;cache.execute(pass, [a], 1);a.count=3;cache.execute(pass, [a], 1);
  assert.equal(cache.diagnostics.reuses, 1);
});

test('adjacent native draws retain only identical bindings in direct passes and bundles', () => {
  const pipeline = {}, camera = {}, objects = {}, position = {}, indexBuffer = {};
  const node = (group, offset, normal, changes = {}) => draw({pipeline, instanceCount: 1,
    nodeProgram: {groups: [{group, offsets: [0]}, {group: objects, offsets: [256, offset]}]},
    vertexBuffers: [position, normal], indexBuffer, indexFormat: 'uint16', ...changes});
  const other = {}, a = {}, b = {};
  const commands = [node(camera, 0, a), node(camera, 256, a),
    node(other, 256, b, {indexFormat: 'uint32'}), node(other, 256, b, {indexBuffer: {}}),
    node(other, 256, b, {pipeline: {}})];
  for (const bundled of [false, true]) {
    const device = bundleDevice(), pass = device.pass(), config = parameters();
    const calls = bundled ? createAnimationRenderBundleCache(device, config).execute(pass, commands, commands.length)
      : encodeAnimationDraws(pass, commands, commands.length, config);
    assert.equal(calls, 5);
    assert.equal(device.pipelines, 2);
    assert.deepEqual(device.bindings, [0, 1, 1, 0]);
    assert.equal(device.vertexBinds, 3);
    assert.equal(device.indexBinds, 4);
    for (const [i, command] of commands.entries()) {
      const actual = pass.record.draws[i];
      assert.equal(actual.pipeline, command.pipeline);
      assert.equal(actual.index.buffer, command.indexBuffer);
      assert.equal(actual.index.format, command.indexFormat);
      assert.equal(actual.vertices.get(1), command.vertexBuffers[1]);
      assert.equal(actual.groups.get(0).group, command.nodeProgram.groups[0].group);
      assert.deepEqual(actual.groups.get(1).offsets, command.nodeProgram.groups[1].offsets);
    }
    // A new direct span must rebind even after executing an empty bundle list.
    pass.executeBundles([]);
    encodeAnimationDraws(pass, commands, 1, config);
    assert.equal(device.pipelines, 3);
  }
});

test('native state never crosses observed draws or fixed draws sharing a pipeline', () => {
  const device = bundleDevice(), pass = device.pass(), pipeline = {};
  const backend = createThreeBackendOperations({info: {frame: 1}, inspector: {}});
  const config = {...parameters(), operations: backend._capture({})};
  const node = draw({pipeline, instanceCount: 1, nodeProgram: {groups: [{group: {}, offset: 256}]}});
  const original = backend.draw;
  backend.draw = function (...args) {
    const calls = original.apply(this, args);
    pass.executeBundles([]);
    return calls;
  };
  const commands = [node, {...node, source: {object: 1}}, node, node, draw({pipeline}), node];
  assert.ok(canRecycleNodeBindings(commands));
  assert.equal(encodeAnimationDraws(pass, commands, commands.length, config), commands.length);
  assert.equal(canRecycleNodeBindings(commands), false);
  assert.equal(device.pipelines, 5);
  assert.equal(pass.record.draws[4].groups.get(0).group, config.bindGroup);
  assert.equal(pass.record.draws[5].groups.get(0).group, node.nodeProgram.groups[0].group);
});

test('a throwing draw observer can retain bindings from earlier commands', () => {
  const device = bundleDevice(), backend = createThreeBackendOperations({info: {frame: 1}, inspector: {}});
  const config = {...parameters(), operations: backend._capture({})};
  const node = draw({instanceCount: 1, nodeProgram: {groups: [{group: {}, offset: 256}]}});
  const commands = [node, {...node, source: {object: 1}}];
  encodeAnimationDraws(device.pass(), commands, 2, config);
  assert.ok(canRecycleNodeBindings(commands));
  backend._drawObject = list => {
    assert.equal(list[0].nodeProgram, node.nodeProgram);
    assert.equal(canRecycleNodeBindings(list), false);
    throw Error('observer');
  };
  assert.throws(() => encodeAnimationDraws(device.pass(), commands, 2, config), /observer/);
  assert.equal(canRecycleNodeBindings(commands), false);
});

test('direct and bundled native draws encode every dynamic offset and own their cache snapshots', () => {
  const device = bundleDevice(), config = parameters(), cache = createAnimationRenderBundleCache(device, config);
  const offsets = [256, 256], command = draw({instanceCount: 1, nodeProgram: {groups: [
    {group: {}, offset: 256, offsets}, {group: {}, offset: null, offsets: []},
  ]}}), pass = device.pass();
  encodeAnimationDraws(pass, [command], 1, config);
  assert.deepEqual(pass.record.draws[0].groups.get(0).offsets, [256, 256]);
  assert.deepEqual(pass.record.draws[0].groups.get(1).offsets, []);
  cache.execute(pass, [command], 1); const original = pass.record.executions[0][0];
  offsets[1] = 512; cache.execute(pass, [command], 1);
  assert.deepEqual(pass.record.draws.at(-1).groups.get(0).offsets, [256, 512]);
  assert.deepEqual(original.draws[0].groups.get(0).offsets, [256, 256]);
  command.nodeProgram.groups[0].offsets = [256, 256]; cache.execute(pass, [command], 1);
  assert.equal(pass.record.executions.at(-1)[0], original);
  assert.deepEqual([cache.diagnostics.builds, cache.diagnostics.reuses], [2, 1]);
});

test('native batch ordinals reach indexed and nonindexed draws and invalidate recorded bundles', () => {
  for (const indexed of [false, true]) {
    const device = bundleDevice(), config = parameters(), cache = createAnimationRenderBundleCache(device, config);
    const command = draw({first: 6, count: 12, firstInstance: 3, instanceCount: 1,
      nodeProgram: {groups: [{group: {}, offset: null}]},
      ...(indexed ? {indexBuffer: {}, indexFormat: 'uint16'} : {})});
    const pass = device.pass(), expected = id => indexed ? [12, 1, 6, 0, id] : [12, 1, 6, id];
    encodeAnimationDraws(pass, [command], 1, config);
    assert.deepEqual(pass.record.draws[0].args, expected(3));
    cache.execute(pass, [command], 1); const first = pass.record.executions[0][0];
    command.firstInstance = 1; cache.execute(pass, [command], 1);
    assert.deepEqual(pass.record.draws.at(-1).args, expected(1));
    assert.deepEqual(first.draws[0].args, expected(3));
    command.firstInstance = 3; cache.execute(pass, [command], 1);
    assert.equal(pass.record.executions.at(-1)[0], first);
    delete command.firstInstance; encodeAnimationDraws(pass, [command], 1, config);
    assert.deepEqual(pass.record.draws.at(-1).args, expected(0));
    assert.deepEqual([cache.diagnostics.builds, cache.diagnostics.reuses], [2, 1]);
  }
});

test('instancing preserves native calls, firstInstance and BLEND order', () => {
  const device = bundleDevice(), cache = createAnimationRenderBundleCache(device, {...parameters(),instancing:true});
  const a=draw({indexBuffer:{},indexFormat:'uint16'}), b={...a,record:{...a.record,alphaMode:'BLEND'}};
  const pass=device.pass();
  assert.equal(cache.execute(pass,[a,a,b,b,a],5),4);
  assert.deepEqual(pass.record.draws.map(d=>d.args),[[3,2,0,0,0],[3,1,0,0,2],[3,1,0,0,3],[3,1,0,0,4]]);
  cache.execute(pass,[a,a,b,b,a],5);assert.equal(device.calls,4);
});

test('native instance counts reach direct and bundled draws while empty draws emit no GPU work', () => {
  for (const indexed of [false, true]) {
    const device = bundleDevice(), config = parameters(), cache = createAnimationRenderBundleCache(device, config);
    const native = count => draw({first: 2, count: 6, instanceCount: count,
      nodeProgram: {groups: [{group: {}, offset: null}]},
      ...(indexed ? {indexBuffer: {}, indexFormat: 'uint16'} : {})});
    const commands = [native(0), native(4), {...native(7), count: 0}], direct = device.pass(), bundled = device.pass();
    const expected = indexed ? [6, 4, 2, 0, 0] : [6, 4, 2, 0];
    assert.equal(encodeAnimationDraws(direct, commands, commands.length, config), 1);
    assert.deepEqual(direct.record.draws.map(value => value.args), [expected]);
    assert.equal(cache.execute(bundled, commands, commands.length), 1);
    assert.deepEqual(bundled.record.draws.map(value => value.args), [expected]);
    commands[1].instanceCount = 2;
    assert.equal(cache.execute(bundled, commands, commands.length), 1);
    assert.equal(bundled.record.draws.at(-1).args[1], 2);
    assert.equal(cache.diagnostics.builds, 2, 'a changed instance count selects a new recorded command');
    commands[1].instanceCount = 0;
    assert.equal(cache.execute(bundled, commands, commands.length), 0);
    assert.equal(bundled.record.draws.length, 2);
  }
});

test('all state is rebound for direct draws after both a bundle and an empty executeBundles', () => {
  const device=bundleDevice(),config=parameters(),cache=createAnimationRenderBundleCache(device,config),
    a=draw({indexBuffer:{},indexFormat:'uint16'}),b=draw({indexBuffer:{},indexFormat:'uint32'}),pass=device.pass();
  a.record={...a.record,lit:true,textureGroup:{},surfaceBuffer:{}};
  b.record={...b.record,lit:true,textureGroup:{},surfaceBuffer:{}};
  const lightA={},lightB={};cache.execute(pass,[a],1,lightA);
  encodeAnimationDraws(pass,[b],1,{...config,lightGroup:lightB});
  pass.executeBundles([]);encodeAnimationDraws(pass,[a],1,{...config,lightGroup:lightA});
  assert.deepEqual(pass.record.draws.map(d=>d.pipeline),[a.pipeline,b.pipeline,a.pipeline]);
  assert.equal(pass.record.draws[1].groups.get(2).group,lightB);
  assert.equal(pass.record.draws[1].vertices.get(1),b.record.surfaceBuffer);
  assert.equal(pass.record.draws[1].index.buffer,b.indexBuffer);
});

test('a replacement span remains reachable after it evicts the last schedule in its bucket', () => {
  const device = bundleDevice(), cache = createAnimationRenderBundleCache(device, {...parameters(), maxBundles: 2});
  const spans = [0, 3, 8, 2], a = draw({instanceCount: 20, instanceBindGroup: {}, instanceSpans: spans});
  const b = {...a, pipeline: {}};
  for (const [command, middle] of [[a, 8], [b, 13], [a, 13], [b, 13], [a, 13]]) {
    spans[2] = middle;
    const pass = device.pass();
    cache.execute(pass, [command], 1);
    assert.deepEqual(pass.record.draws.map(d => d.args.at(-1)), [0, middle]);
  }
  assert.equal(cache.diagnostics.builds, 3);
  assert.equal(cache.diagnostics.evictions, 1);
  assert.equal(cache.diagnostics.reuses, 2);
});

test('a repeated bundle checks each pipeline once and still detects a late dynamic offset change', () => {
  const device = bundleDevice(), cache = createAnimationRenderBundleCache(device, {...parameters(), maxDraws: 4096});
  const pass = device.pass(), pipeline = {}, group = {}, vertex = {};
  let reads = 0;
  const commands = Array.from({length: 4001}, (_, i) => {
    const command = draw({vertexBuffers: [vertex], instanceCount: i === 4000 ? 10 : 1,
      nodeProgram: {groups: [{group, offsets: [i * 256]}]}});
    Object.defineProperty(command, 'pipeline', {get() { reads++; return pipeline; }});
    return command;
  });
  cache.execute(pass, commands, commands.length);
  reads = 0;
  assert.equal(cache.execute(pass, commands, commands.length), 4001);
  assert.equal(reads, commands.length);
  commands[4000].nodeProgram.groups[0].offsets[0] = 0;
  assert.equal(cache.execute(pass, commands, commands.length), 4001);
  assert.equal(pass.record.draws.length, 12003);
  assert.deepEqual(pass.record.draws[8001].groups.get(0).offsets, [4000 * 256]);
  assert.deepEqual(pass.record.draws.at(-1).groups.get(0).offsets, [0]);
  assert.equal(device.encoders.length, 2);
});

test('cache is bounded, least-recently-used entries evict, and retirement drops borrowed resources', () => {
  const device=bundleDevice(),cache=createAnimationRenderBundleCache(device,{...parameters(),maxBundles:2,maxDraws:2}),
    pass=device.pass(),a=draw(),b=draw(),c=draw();
  for(const d of [a,b,a,c,a])cache.execute(pass,[d],1);
  assert.equal(cache.diagnostics.evictions,1);assert.equal(cache.diagnostics.reuses,2);
  cache.execute(pass,[b],1);assert.equal(cache.diagnostics.builds,4);
  assert.ok(cache.diagnostics.cachedDraws<=4);
  assert.throws(()=>cache.execute(pass,[a,b,c],3),RangeError);
  cache.clear();assert.equal(cache.diagnostics.cachedBundles,0);
  cache.execute(pass,[a],1);cache.dispose();assert.equal(cache.diagnostics.cachedDraws,0);
  assert.throws(()=>cache.execute(pass,[a],1),/disposed/);
});

test('empty frames allocate nothing and attachment layouts are fixed per device cache', () => {
  for(const [format,depthFormat,sampleCount] of [[null,'depth32float',1],['rgba8unorm',null,4]]){
    const device=bundleDevice(),cache=createAnimationRenderBundleCache(device,{...parameters(),format,depthFormat,sampleCount}),pass=device.pass();
    assert.equal(cache.execute(pass,[],0),0);assert.equal(device.encoders.length,0);assert.equal(pass.record.executions.length,0);
    cache.execute(pass,[draw()],1);
    assert.deepEqual(device.encoders[0].descriptor.colorFormats,format===null?[]:[format]);
    assert.equal(device.encoders[0].descriptor.depthStencilFormat,depthFormat??undefined);
    assert.equal(device.encoders[0].descriptor.sampleCount,sampleCount);
  }
  const device=bundleDevice(),formats=['rgba8unorm','rgba16float'];
  const cache=createAnimationRenderBundleCache(device,{...parameters(),colorFormats:formats}),pass=device.pass();
  formats[1]='r32float'; cache.execute(pass,[draw()],1);
  assert.deepEqual(device.encoders[0].descriptor.colorFormats,['rgba8unorm','rgba16float']);
});

test('bundle creation, finish and execution failures never publish a reusable entry or replay directly', () => {
  for(const property of ['createError','finishError','executeError']){
    const device=bundleDevice(),cache=createAnimationRenderBundleCache(device,parameters()),pass=device.pass(),error=new Error(property);
    device[property]=error;
    assert.throws(()=>cache.execute(pass,[draw()],1),e=>e===error);
    assert.equal(cache.diagnostics.cachedBundles,0);assert.equal(pass.record.draws.length,0);
  }
  assert.throws(()=>createAnimationRenderBundleCache({},parameters()),TypeError);
  for(const options of [{maxBundles:0},{maxBundles:65},{maxDraws:0}])
    assert.throws(()=>createAnimationRenderBundleCache(bundleDevice(),{...parameters(),...options}),RangeError);
});
