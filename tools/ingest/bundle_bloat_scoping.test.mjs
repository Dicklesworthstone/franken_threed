import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";
import { pathToFileURL } from "node:url";
import { buildApplication, inferReachableLibraryKernels } from "./build_application.mjs";
import { numericApplicationSettings } from "./numeric_specialization.mjs";
import { numericKernelRollupPlugin } from "./numeric_rollup.mjs";
import { marchingCubesRollupPlugin } from "./marching_cubes_rollup.mjs";

test("numeric graph and emitted ESM share private adapters without admitting unknown IDs", async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "f3d-kernel-graph-"));
  const entry = path.join(dir, "entry.mjs");
  const adapter = "\0f3d-marching-cubes-adapter";
  const matrix = "\0f3d-matrix-multiply-adapter";
  const local = path.join(dir, "numeric_kernel_runtime.mjs");
  fs.writeFileSync(local, "export const owner = 'application';");
  fs.writeFileSync(entry, `
    export { marchingCubesDiagnostics as read } from ${JSON.stringify(adapter)};
    export const lazy = () => import(${JSON.stringify(matrix)});
    export const pick = flag => import(flag ? ${JSON.stringify(matrix)} : "./numeric_kernel_runtime.mjs");
  `);
  const transformed = new Set();
  const built = await buildApplication(entry, path.join(dir, "out"), {
    specializeNumeric: true, includeGraph: true,
    transformModule(_code, {url}) { transformed.add(url); },
  });
  const modules = built.moduleGraph.modules;
  const root = modules[pathToFileURL(entry).href];
  const [direct] = root.static_imports, [lazy, pick] = root.dynamic_imports;
  assert.equal(direct.is_reexport, true);
  assert.equal(lazy.claims_closure, true);
  assert.equal(pick.claims_closure, true);
  assert.equal(pick.resolved_targets.length, 2);
  const runtime = edge => modules[edge.resolved_id].static_imports
    .find(imp => imp.specifier === "./numeric_kernel_runtime.mjs").resolved_id;
  assert.equal(runtime(direct), runtime(lazy));
  assert.ok(modules[runtime(direct)]);
  assert.deepEqual(transformed, new Set([root.source_url, pathToFileURL(local).href]));
  const enabled = inferReachableLibraryKernels(built.moduleGraph, entry, {
    read: url => ({code: fs.readFileSync(new URL(url), "utf8")}),
  });
  assert.ok(enabled.has("marchingCubes"));
  assert.ok(!enabled.has("geometryBounds"));
  const api = await import(pathToFileURL(path.join(built.outDir, built.entryFiles[0])));
  assert.equal(api.read({}).initialized, false);
  assert.equal((await api.lazy()).matrixMultiplyDiagnostics({}).wasmCalls, 0);
  assert.equal(await api.pick(true), await api.lazy());
  assert.equal((await api.pick(false)).owner, "application");

  const invalid = {code: "ERR_INVALID_MODULE_SPECIFIER"};
  await assert.rejects(buildApplication(entry, path.join(dir, "plain"), {includeGraph: true}), invalid);
  const unknown = path.join(dir, "unknown.mjs");
  fs.writeFileSync(unknown, `import ${JSON.stringify("\0f3d-unknown-adapter")};`);
  await assert.rejects(buildApplication(unknown, path.join(dir, "bad"), {specializeNumeric: true}), invalid);
});

test("ordinary attribute and interpolation calls select their pinned kernels without diagnostic imports", async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "f3d-kernel-calls-"));
  const entry = path.join(dir, "entry.mjs");
  fs.writeFileSync(entry, `
    import {Float32BufferAttribute, Matrix3, LinearInterpolant as Sample} from "three";
    const attribute = new Float32BufferAttribute([1, 2, 3], 3);
    attribute.applyMatrix3(new Matrix3().set(2,0,0, 0,3,0, 0,0,4));
    export const values = Array.from(attribute.array);
    export const sample = new Sample(new Float32Array([0,1]), new Float32Array([1,5]), 1).evaluate(.5)[0];
  `);
  const built = await buildApplication(entry, path.join(dir, "out"), {
    specializeNumeric: true, packageRootUrl: new URL("../../upstream/three.js/", import.meta.url).href,
  });
  const families = built.numericSpecialization.libraryKernels;
  assert.equal(families.geometryTransforms.compiledModules, 1);
  assert.equal(families.animationInterpolants.compiledModules, 1);
  assert.equal(families.geometryTangents.compiledModules, 0);
  assert.equal(families.geometryNormals.compiledModules, 0);
  const api = await import(pathToFileURL(path.join(built.outDir, built.entryFiles[0])));
  assert.deepEqual(api.values, [2, 6, 12]);
  assert.equal(api.sample, 3);
});

test("H1 polyhedra and extrusions execute only the two constructor normal variants", async t => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "f3d-solid-"));
  const entry = path.join(dir, "entry.mjs");
  const upstream = new URL("../../upstream/three.js/", import.meta.url);
  const original = await import(new URL("build/three.core.js", upstream));
  const html = fs.readFileSync(new URL("examples/webgpu_performance_renderbundle.html", upstream), "utf8");
  const init = html.slice(html.indexOf("function initGeometries()"), html.indexOf("function initMesh("));
  const h1 = `export function h1() { let geometries; ${init} initGeometries(); return geometries; }`;
  const oracle = path.join(dir, "oracle.mjs");
  fs.writeFileSync(oracle, `import * as THREE from "${new URL("build/three.core.js", upstream)}"; ${h1}`);
  fs.writeFileSync(entry, `
    import * as THREE from 'three/webgpu';
    import { IcosahedronGeometry as Solid, ExtrudeGeometry as Sweep } from 'three/webgpu';
    ${h1}
    export const smooth = () => new Solid(2, 4);
    export const extrude = () => new Sweep();
  `);
  const built = await buildApplication(entry, path.join(dir, "out"), {
    specializeNumeric: true, packageRootUrl: upstream.href,
  });
  const report = built.numericSpecialization.libraryKernels.geometryNormals;
  assert.equal(report.compiledModules, 1);
  assert.equal(report.modules.find(m => m.compiledMethods.length).wasmVariants, 2);

  // Count completed calls by their compiler manifest without importing a
  // diagnostic adapter into the application (which would force discovery).
  const Native = WebAssembly.Instance, calls = [];
  t.after(() => { WebAssembly.Instance = Native; });
  WebAssembly.Instance = function(module, imports) {
    const instance = new Native(module, imports);
    const [section] = WebAssembly.Module.customSections(module, "f3d.numeric-kernel");
    const name = section && JSON.parse(new TextDecoder().decode(section)).sourceName;
    if (!name?.startsWith("pinned BufferGeometry.")) return instance;
    return { exports: { memory: instance.exports.memory, run(...args) {
      const result = instance.exports.run(...args);
      calls.push(name.slice("pinned BufferGeometry.".length));
      return result;
    } } };
  };
  const api = await import(pathToFileURL(path.join(built.outDir, built.entryFiles[0])));
  const compare = (a, b) => {
    assert.equal(a.type, b.type);
    assert.deepEqual(a.attributes.normal.array, b.attributes.normal.array);
    assert.equal(a.attributes.normal.version, b.attributes.normal.version);
  };
  const actual = api.h1(), reference = (await import(pathToFileURL(oracle))).h1();
  assert.equal(actual.length, 15);
  actual.forEach((geometry, i) => compare(geometry, reference[i]));
  const pair = ["computeVertexNormals", "normalizeNormals"];
  assert.deepEqual(calls, Array(5).fill(pair).flat());
  calls.length = 0;
  compare(api.smooth(), new original.IcosahedronGeometry(2, 4));
  compare(api.extrude(), new original.ExtrudeGeometry());
  assert.deepEqual(calls, ["normalizeNormals", ...pair]);
  const g = api.extrude(), control = new original.ExtrudeGeometry();
  const getX = g.attributes.position.getX;
  let reads = 0;
  g.attributes.position.getX = function(i) { reads++; return getX.call(this, i); };
  calls.length = 0;
  g.computeVertexNormals(); control.computeVertexNormals(); compare(g, control);
  assert.equal(reads, g.attributes.position.count);
  assert.deepEqual(calls, ["normalizeNormals"]);
  g.attributes.position.getX = getX;
  calls.length = 0;
  g.computeVertexNormals(); control.computeVertexNormals(); compare(g, control);
  assert.deepEqual(calls, pair);
});

test("normal construction hints respect imports and leave explicit requests unrestricted", () => {
  function discover(...sources) {
    const modules = Object.fromEntries(sources.map((code, i) => ["file:///app" + i + ".mjs", {code}]));
    return inferReachableLibraryKernels({modules}, "/app0.mjs", {read: id => modules[id]});
  }
  const aliased = "import {ExtrudeGeometry as Solid} from 'three'; new Solid()";
  assert.ok(discover(aliased).has("constructorNormalsOnly"));
  for (const name of ["Polyhedron", "Octahedron", "Icosahedron", "Dodecahedron", "Tetrahedron"]) {
    assert.ok(discover(`import * as T from 'three/webgpu'; new T['${name}Geometry']()`).has("constructorNormalsOnly"));
  }
  for (const source of [
    "import {ExtrudeGeometry} from 'three'; /* new ExtrudeGeometry() */",
    "import * as T from 'three'; new T.BoxGeometry(); const text = 'new T.IcosahedronGeometry()'",
    "import {ExtrudeGeometry} from './custom.js'; new ExtrudeGeometry()",
    "class PolyhedronGeometry {} new PolyhedronGeometry()",
  ]) assert.equal(discover(source).has("geometryNormals"), false);
  for (const sources of [[aliased, "g.normalizeNormals()"], ["g.computeVertexNormals()", aliased]]) {
    const enabled = discover(...sources);
    assert.ok(enabled.has("geometryNormals"));
    assert.equal(enabled.has("constructorNormalsOnly"), false);
  }
});

test("centering XYZ data discovers both indirect kernels without adapter imports", async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "f3d-center-"));
  const entry = path.join(dir, "entry.mjs");
  const upstream = new URL("../../upstream/three.js/", import.meta.url);
  const {XYZLoader} = await import(new URL("examples/jsm/loaders/XYZLoader.js", upstream));
  const points = fs.readFileSync(new URL("examples/models/xyz/helix_201.xyz", upstream), "utf8");
  fs.writeFileSync(entry, `
    import {XYZLoader} from "three/addons/loaders/XYZLoader.js";
    export const parse = raw => new XYZLoader().parse(raw);
    export const center = geometry => geometry.center();
  `);
  const built = await buildApplication(entry, path.join(dir, "out"), {
    specializeNumeric: true, packageRootUrl: upstream.href,
  });
  const families = built.numericSpecialization.libraryKernels;
  assert.equal(families.geometryBounds.compiledModules, 1);
  assert.equal(families.geometryTransforms.compiledModules, 1);
  const api = await import(pathToFileURL(path.join(built.outDir, built.entryFiles[0])));
  const actual = api.parse(points), expected = new XYZLoader().parse(points);
  const position = actual.attributes.position, storage = position.array;
  assert.equal(position.count, 201);
  for (const edited of [false, true]) {
    const observed = [];
    if (edited) for (const g of [actual, expected]) {
      const a = g.attributes.position, original = a.getX, calls = [];
      a.array[0] = 20;
      a.getX = function(i) { calls.push(i); return original.call(this, i); };
      observed.push(calls);
    }
    assert.equal(api.center(actual), actual);
    expected.center();
    assert.equal(actual.attributes.position, position);
    assert.equal(position.array, storage);
    assert.deepEqual(storage, expected.attributes.position.array);
    assert.equal(position.version, expected.attributes.position.version);
    for (const end of ["min", "max"]) assert.deepEqual(actual.boundingBox[end].toArray(), expected.boundingBox[end].toArray());
    if (edited) {
      assert.ok(observed[1].length > 0);
      assert.deepEqual(observed[0], observed[1]);
    }
  }
});

test("direct Box3 scans select only bounds, while comments and center properties select neither", () => {
  const id = "file:///app.mjs";
  const discover = code => inferReachableLibraryKernels({modules: {[id]: {}}}, "/app.mjs", {read: () => ({code})});
  const box = discover("box['setFromBufferAttribute'](attribute)");
  assert.equal(box.has("geometryBounds"), true);
  assert.equal(box.has("geometryTransforms"), false);
  const plain = discover("/* geometry.center(); */ const label = 'box.setFromBufferAttribute(a)'; sprite.center.set(1, 2);");
  assert.equal(plain.has("geometryBounds"), false);
  assert.equal(plain.has("geometryTransforms"), false);
});

test("numericApplicationSettings validates includeLibraryChunks option", () => {
  const def = numericApplicationSettings({});
  assert.equal(def.includeLibraryChunks, false);
  const enabled = numericApplicationSettings({ includeLibraryChunks: true });
  assert.equal(enabled.includeLibraryChunks, true);
  assert.throws(() => numericApplicationSettings({ includeLibraryChunks: "yes" }), TypeError);
});

test("numericKernelRollupPlugin skips pure compiler-runtime chunks by default and compiles user chunks", () => {
  const ingestUrl = new URL("./three_renderer.mjs", import.meta.url).href;
  const plugin = numericKernelRollupPlugin();
  plugin.renderStart();

  const runtimeCode = `export function step(a) { for (let i = 0; i < a.length; i++) a[i] += 1; }`;
  const skipped = plugin.renderChunk(
    runtimeCode,
    {
      name: "f3d-renderer-runtime",
      fileName: "f3d-renderer-runtime.js",
      moduleIds: [ingestUrl, "\0f3d-renderer-route:file:///upstream/three.js/build/three.webgpu.js"],
      imports: [],
      importedBindings: {},
    },
    { format: "es", sourcemap: false },
  );
  assert.equal(skipped, null, "Pure compiler/runtime chunk must not be speculatively compiled by default");

  const fullPlugin = numericKernelRollupPlugin({ includeLibraryChunks: true });
  fullPlugin.renderStart();
  const emittedAssets = [];
  const fakeCtx = { emitFile: (asset) => emittedAssets.push(asset) };
  const compiled = fullPlugin.renderChunk.call(
    fakeCtx,
    runtimeCode,
    {
      name: "f3d-renderer-runtime",
      fileName: "f3d-renderer-runtime.js",
      moduleIds: [ingestUrl],
      imports: [],
      importedBindings: {},
    },
    { format: "es", sourcemap: false },
  );
  assert.ok(compiled && compiled.code.length > runtimeCode.length, "includeLibraryChunks:true must scan runtime chunks");
});

test("inferReachableLibraryKernels prunes heavy unused kernels for minimal scenes and includes them when referenced", () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "f3d-kernel-scope-"));
  const minimalPath = path.join(dir, "minimal.js");
  const richPath = path.join(dir, "rich.js");
  fs.writeFileSync(
    minimalPath,
    `import * as THREE from 'three';
const scene = new THREE.Scene();
const mesh = new THREE.Mesh(new THREE.BoxGeometry(1,1,1), new THREE.MeshStandardMaterial());
scene.add(mesh);`,
  );
  fs.writeFileSync(
    richPath,
    `import * as THREE from 'three';
import { MarchingCubes } from 'three/addons/objects/MarchingCubes.js';
geom.computeVertexNormals();
geom.computeTangents();
geom.computeBoundingBox();
const inst = new THREE.InstancedMesh(geom, mat, 100);
const sk = new THREE.SkinnedMesh(geom, mat);
const mixer = new THREE.AnimationMixer(sk);`,
  );
  const minimalUrl = pathToFileURL(minimalPath).href;
  const richUrl = pathToFileURL(richPath).href;
  const reader = { read: (id) => ({ code: fs.readFileSync(new URL(id), "utf8") }) };

  const minimalSet = inferReachableLibraryKernels(
    { modules: { [minimalUrl]: {}, "file:///x/upstream/three.js/build/three.core.js": {} } },
    minimalPath,
    reader,
    null,
  );
  assert.equal(minimalSet.has("geometryNormals"), false);
  assert.equal(minimalSet.has("geometryTangents"), false);
  assert.equal(minimalSet.has("geometryTransforms"), false);
  assert.equal(minimalSet.has("geometryBounds"), false);
  assert.equal(minimalSet.has("marchingCubes"), false);
  assert.equal(minimalSet.has("transformBatches"), true);
  assert.equal(minimalSet.has("matrixMultiplication"), true);

  const richSet = inferReachableLibraryKernels(
    { modules: { [richUrl]: {}, "file:///x/upstream/three.js/build/three.core.js": {} } },
    richPath,
    reader,
    null,
  );
  for (const expected of [
    "marchingCubes",
    "geometryNormals",
    "geometryTangents",
    "geometryBounds",
    "instancedMatrixUpdates",
    "skeletonUpdates",
    "skinnedBounds",
    "animationInterpolants",
    "propertyMixers",
  ]) {
    assert.equal(richSet.has(expected), true, `Expected reachable kernel family ${expected}`);
  }
});

test("marchingCubesRollupPlugin accepts enabledKernels option", () => {
  const plugin = marchingCubesRollupPlugin({ enabledKernels: new Set(["matrixMultiplication"]) });
  assert.equal(plugin.name, "f3d-marching-cubes");
});
