import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";
import { pathToFileURL } from "node:url";
import { rollup } from "rollup";
import { buildApplication, inferReachableLibraryKernels } from "./build_application.mjs";
import { bundleWithRollup } from "./bundler.mjs";
import { numericApplicationSettings } from "./numeric_specialization.mjs";
import { numericKernelRollupPlugin } from "./numeric_rollup.mjs";
import { marchingCubesRollupPlugin, numericRuntimeModules } from "./marching_cubes_rollup.mjs";

test("library loops in HTML name the exact document range only for unchanged inline code", async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "f3d-loop-offsets-"));
  const entry = path.join(dir, "demo.html");
  const loop = "for(let i=0;i<group.children.length;i++){const child=group.children[i];child.rotation.x+=0.25;}";
  const html = ['<title>🌐</title>', '<script type="module" data-x=">">export function tick(group){' + loop + '}</script>',
    '<script type="module">export function step(group){', '  ' + loop + '}</script>'].join("\n");
  fs.writeFileSync(entry, html, {flag: "wx"});
  const build = async transformModule => {
    const result = await bundleWithRollup(entry, {specializeNumeric: true, transformModule});
    const report = result.numericSpecialization;
    assert.deepEqual(JSON.parse(result.files[report.reportFile]), report);
    const modules = report.libraryKernels.eulerUpdates.modules;
    return modules.sort((a, b) => a.id.localeCompare(b.id)).map(m => m.loops[0]);
  };
  const loops = await build();
  assert.equal(loops.length, 2);
  for (const [index, {sourceSpan, documentSpan}] of loops.entries()) {
    const start = index ? html.lastIndexOf(loop) : html.indexOf(loop);
    assert.equal(sourceSpan.line, index + 1);
    assert.deepEqual(documentSpan, {url: pathToFileURL(entry).href, start, end: start + loop.length,
      line: index ? 4 : 2, column: start - html.lastIndexOf("\n", start) - 1});
  }
  const [changed, unchanged] = await build(code => code.startsWith("export function tick") ? "\n" + code : code);
  assert.equal(changed.sourceSpan.line, 2);
  assert.equal(changed.documentSpan, undefined);
  assert.deepEqual(unchanged.documentSpan, loops[1].documentSpan);
});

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
  assert.equal(families.eulerUpdates.compiledModules, 0);
  assert.equal(families.eulerUpdates.compiledLoops, 0);
  const api = await import(pathToFileURL(path.join(built.outDir, built.entryFiles[0])));
  assert.deepEqual(api.values, [2, 6, 12]);
  assert.equal(api.sample, 3);
});

test("a renamed Euler loop in a separate module selects its kernel without a diagnostic import", async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "f3d-euler-scope-"));
  const entry = path.join(dir, "entry.mjs");
  fs.writeFileSync(entry, `
    import {Group, Object3D} from "three";
    import {turn} from "./update.mjs";
    const assembly = new Group(), part = new Object3D();
    assembly.add(part); turn(assembly);
    export const value = part.rotation.x;
  `);
  fs.writeFileSync(path.join(dir, "update.mjs"), `
    export function turn(owner) {
      for (let i = 0; i < owner.children.length; i++) {
        const part = owner.children[i];
        part.rotation.x += 0.25;
      }
    }
  `);
  const built = await buildApplication(entry, path.join(dir, "out"), {
    specializeNumeric: true, packageRootUrl: new URL("../../upstream/three.js/", import.meta.url).href,
  });
  const {eulerUpdates} = built.numericSpecialization.libraryKernels;
  assert.equal(eulerUpdates.compiledModules, 1);
  assert.equal(eulerUpdates.compiledLoops, 1);
  const api = await import(pathToFileURL(path.join(built.outDir, built.entryFiles[0])));
  assert.equal(api.value, 0.25);
});

function observeGeometryKernels(t, prefix) {
  // Trace completed Wasm calls without forcing any family through a
  // diagnostic import in the application graph.
  const Native = WebAssembly.Instance, calls = [];
  t.after(() => { WebAssembly.Instance = Native; });
  WebAssembly.Instance = function(module, imports) {
    const instance = new Native(module, imports);
    const [section] = WebAssembly.Module.customSections(module, "f3d.numeric-kernel");
    const name = section && JSON.parse(new TextDecoder().decode(section)).sourceName;
    if (!name?.startsWith(prefix)) return instance;
    return { exports: { memory: instance.exports.memory, run(...args) {
      const result = instance.exports.run(...args);
      calls.push(name.slice(prefix.length));
      return result;
    } } };
  };
  return calls;
}

test("H5 builds its translation site without the two unused update kernels", async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "f3d-translation-"));
  const entry = path.join(dir, "entry.mjs");
  const upstream = new URL("../../upstream/three.js/", import.meta.url);
  const html = fs.readFileSync(new URL("examples/webgl_instancing_dynamic.html", upstream), "utf8");
  const loop = html.slice(html.indexOf("for ( let i = 0; i < mesh.count;"), html.indexOf("mesh.computeBoundingSphere();"));
  fs.writeFileSync(entry, `
    import {InstancedMesh, BufferGeometry, MeshBasicMaterial, Object3D} from "three";
    export const mesh = new InstancedMesh(new BufferGeometry(), new MeshBasicMaterial(), 3);
    export const dummy = new Object3D();
    const seeds = [0, .25, .5], animation = {t: 0};
    export function step(time) { ${loop} }
  `);
  const built = await buildApplication(entry, path.join(dir, "out"), {
    specializeNumeric: true, packageRootUrl: upstream.href,
  });
  const {instancedMatrixUpdates: matrices, eulerUpdates} = built.numericSpecialization.libraryKernels;
  assert.equal(matrices.compiledLoops, 1);
  assert.equal(matrices.compiledModules, 0);
  assert.equal(eulerUpdates.compiledModules, 0);
  const {mesh, dummy, step} = await import(pathToFileURL(path.join(built.outDir, built.entryFiles[0])));
  step(1);
  assert.equal(mesh.instanceMatrix.array[13], Math.fround(Math.abs(Math.sin(2))));
  const changes = [];
  dummy.quaternion._onChange(() => changes.push(dummy.position.y));
  step(2);
  assert.equal(changes.length, 3);
  assert.equal(mesh.instanceMatrix.array[13], Math.fround(Math.abs(Math.sin(4))));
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

  const calls = observeGeometryKernels(t, "pinned BufferGeometry.");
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

test("OrbitControls vector math does not ship the attribute transform variants", async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "f3d-orbit-"));
  const entry = path.join(dir, "entry.mjs");
  fs.writeFileSync(entry, `
    export { OrbitControls } from "three/addons/controls/OrbitControls.js";
    export { PerspectiveCamera } from "three";
  `);
  const built = await buildApplication(entry, path.join(dir, "out"), {
    specializeNumeric: true, packageRootUrl: new URL("../../upstream/three.js/", import.meta.url).href,
  });
  const {geometryTransforms} = built.numericSpecialization.libraryKernels;
  assert.equal(geometryTransforms.compiledModules, 0);
  const {OrbitControls, PerspectiveCamera} = await import(pathToFileURL(path.join(built.outDir, built.entryFiles[0])));
  const camera = new PerspectiveCamera();
  camera.position.z = 5;
  const controls = new OrbitControls(camera);
  controls.autoRotate = true;
  controls.update(1 / 60);
  assert.notEqual(camera.position.x, 0);
  assert.ok(Math.abs(camera.position.length() - 5) < 1e-12);
});

test("indirect geometry transforms update both attributes even without explicit matrix calls", async t => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "f3d-affine-"));
  const entry = path.join(dir, "entry.mjs");
  fs.writeFileSync(entry, `
    import { BoxGeometry as Box } from "three";
    export function make() {
      const shape = new Box(1, 2, 3);
      return shape.rotateX(.25).scale(1, 3, -2).translate(-4, 0, 5);
    }
  `);
  const upstream = new URL("../../upstream/three.js/", import.meta.url);
  const built = await buildApplication(entry, path.join(dir, "out"), {
    specializeNumeric: true, packageRootUrl: upstream.href,
  });
  const report = built.numericSpecialization.libraryKernels.geometryTransforms;
  assert.equal(report.compiledModules, 1);
  assert.equal(report.modules.find(m => m.compiledMethods.length).wasmVariants, 12);
  const {BoxGeometry} = await import(new URL("build/three.core.js", upstream));
  const expected = new BoxGeometry(1, 2, 3).rotateX(.25).scale(1, 3, -2).translate(-4, 0, 5);
  const calls = observeGeometryKernels(t, "pinned BufferAttribute.");
  const api = await import(pathToFileURL(path.join(built.outDir, built.entryFiles[0])));
  const actual = api.make();
  for (const name of ["position", "normal", "uv"]) {
    assert.deepEqual(actual.attributes[name].array, expected.attributes[name].array);
    assert.equal(actual.attributes[name].version, expected.attributes[name].version);
  }
  assert.deepEqual(calls, Array(3).fill(["applyMatrix4", "applyNormalMatrix"]).flat());
  // A later change to integer storage must still execute the original loop.
  calls.length = 0;
  for (const g of [actual, expected]) {
    const position = g.attributes.position;
    position.array = new Int16Array(position.array);
    g.translate(3, -2, 1);
  }
  assert.deepEqual(actual.attributes.position.array, expected.attributes.position.array);
  assert.equal(actual.attributes.position.version, expected.attributes.position.version);
  assert.deepEqual(calls, ["applyNormalMatrix"]);
});

function discover(...sources) {
  const modules = Object.fromEntries(sources.map((code, i) => ["file:///app" + i + ".mjs", {
    code, content_hash: "sha256:" + createHash("sha256").update(code).digest("hex"),
  }]));
  return inferReachableLibraryKernels({modules}, "/app0.mjs", {read: id => modules[id]});
}

test("geometry hints distinguish camera controls, implicit transforms and full requests", () => {
  const control = name => fs.readFileSync(new URL(
    `../../upstream/three.js/examples/jsm/controls/${name}Controls.js`, import.meta.url), "utf8");
  for (const name of ["Orbit", "FirstPerson", "Drag", "Trackball", "PointerLock"]) {
    assert.equal(discover(control(name)).has("geometryTransforms"), false, name);
  }
  const three = "import * as T from 'three'; ";
  for (const method of ["rotateX", "rotateY", "rotateZ", "scale", "translate", "lookAt"]) {
    assert.ok(discover(three + `new T.BoxGeometry().${method}(1)`).has("indirectTransformsOnly"));
  }
  assert.equal(discover(three + "new T.Group().rotateX(0); ctx.scale(2, 2); /* m.geometry.translate() */")
    .has("geometryTransforms"), false);
  const implicit = "mesh.geometry['rotateY'](1)";
  assert.ok(discover(control("Orbit"), implicit).has("indirectTransformsOnly"));
  for (const direct of [control("Transform"), control("Orbit") + "\n// edited", "a.applyMatrix4(m)", "g.center()"]) {
    for (const sources of [[implicit, direct], [direct, implicit]]) {
      const enabled = discover(...sources);
      assert.ok(enabled.has("geometryTransforms"));
      assert.equal(enabled.has("indirectTransformsOnly"), false);
    }
  }
});

test("normal construction hints respect imports and leave explicit requests unrestricted", () => {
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
  assert.deepEqual(families.geometryBounds.modules.flatMap(m => m.compiledMethods), ["Box3.setFromBufferAttribute"]);
  assert.equal(families.geometryBounds.modules.find(m => m.compiledMethods.length).wasmVariants, 9);
  assert.equal(families.geometryTransforms.compiledModules, 1);
  assert.equal(families.geometryTransforms.modules.find(m => m.compiledMethods.length).wasmVariants, 119);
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

test("scene framing and picking only scan uncached bounds and preserve r186 hit results", async t => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "f3d-picking-"));
  const entry = path.join(dir, "entry.mjs");
  const upstream = new URL("../../upstream/three.js/", import.meta.url);
  const scene = `
    const mesh = new T.Mesh(new T.BoxGeometry(2, 4, 1));
    mesh.position.set(3, 2, -4);
    const ray = new T.Raycaster(new T.Vector3(3.2, 2, 0), new T.Vector3(0, 0, -1));
    export const geometry = mesh.geometry;
    export function query(precise) {
      const box = new T.Box3().setFromObject(mesh, precise);
      const hits = ray.intersectObjects([mesh]);
      return [box.min.toArray(), box.max.toArray(), geometry.boundingSphere.center.toArray(),
        geometry.boundingSphere.radius, hits.map(h => [h.distance, h.point.toArray(), h.faceIndex])];
    }`;
  const oracle = path.join(dir, "oracle.mjs");
  fs.writeFileSync(oracle, `import * as T from "${new URL("build/three.core.js", upstream)}"; ${scene}`);
  fs.writeFileSync(entry, `import * as T from "three"; ${scene}`);
  const built = await buildApplication(entry, path.join(dir, "out"), {
    specializeNumeric: true, packageRootUrl: upstream.href,
  });
  const report = built.numericSpecialization.libraryKernels.geometryBounds;
  assert.equal(report.compiledModules, 1);
  assert.equal(report.modules.find(m => m.compiledMethods.length).wasmVariants, 18);
  const calls = observeGeometryKernels(t, "pinned ");
  const expected = await import(pathToFileURL(oracle));
  const actual = await import(pathToFileURL(path.join(built.outDir, built.entryFiles[0])));
  const box = "Box3.setFromBufferAttribute", radius = "BufferGeometry.computeBoundingSphere radius";
  function compare(precise, scans) {
    calls.length = 0;
    const result = actual.query(precise);
    assert.deepEqual(result, expected.query(precise));
    assert.ok(result[4].length > 0);
    assert.deepEqual(calls.filter(name => /^(Box3|BufferGeometry)\./.test(name)), scans);
  }
  compare(false, [box, box, radius]);
  compare(false, []);
  for (const {geometry: g} of [actual, expected]) {
    g.boundingBox = g.boundingSphere = null;
    g.attributes.position.setX(0, 2);
    g.morphAttributes.position = [g.attributes.position.clone().setXYZ(1, 19, -5, 10)];
  }
  compare(true, [box, box, radius]);
  for (const {geometry: g} of [actual, expected]) {
    const p = g.attributes.position, getX = p.getX;
    p.getX = function(i) { return getX.call(this, i) + .1; };
    g.boundingSphere = null;
  }
  compare(false, [box, box]);
});

test("box, picking and explicit sphere scans select increasingly broad bounds kernels in either order", () => {
  const instances = "const mesh = new THREE.InstancedMesh(g, m, n);";
  for (const code of ["ray.intersectObject(mesh)", "ray.intersectObjects(children)",
    "frustum.intersectsObject(mesh)", "mesh.intersectsFrustum(frustum)"]) {
    assert.equal(discover(code).has("instanceBounds"), false);
    for (const app of [[instances, code], [code, instances], [instances + code]]) {
      const lazy = discover(...app);
      assert.ok(lazy.has("ordinaryRadiusOnly") && lazy.has("instanceBounds"), code);
      assert.equal(lazy.has("instanceRaycast"), code.startsWith("ray."), code);
    }
  }
  assert.equal(discover(instances, "box.setFromObject(mesh)").has("instanceBounds"), false);
  const explicit = instances + "mesh.computeBoundingSphere(); g.applyMatrix4(m);";
  assert.ok(discover(explicit, "picker.intersectObjects(items)").has("instanceRaycast"));
  assert.equal(discover(explicit, "/* picker.intersectObjects(items) */").has("instanceRaycast"), false);
  for (const source of ["box['setFromBufferAttribute'](a)", "box.setFromObject(obj)", "box.expandByObject(obj)",
    "g.computeBoundingBox()", "const scan = g.computeBoundingBox.bind(g)"]) {
    const box = discover(source);
    assert.ok(box.has("geometryBounds") && box.has("boxBoundsOnly"));
    assert.equal(box.has("geometryTransforms"), false);
    for (const pick of ["ray.intersectObject(obj)", "ray.intersectObjects(objects)", "frustum.intersectsObject(obj)"]) {
      for (const pair of [[source, pick], [pick, source]]) {
        const hit = discover(...pair);
        assert.ok(hit.has("ordinaryRadiusOnly") && !hit.has("boxBoundsOnly"));
      }
    }
  }
  const calls = "new Box3().setFromObject(obj); mesh.intersectsFrustum(frustum);";
  const direct = "g.computeBoundingSphere()";
  const adapter = numericRuntimeModules.graphUrl("\0f3d-geometry-bounds-adapter");
  const modules = {"file:///app.mjs": {}, [adapter]: {}};
  for (const full of [discover(direct, calls), discover(calls, direct),
    inferReachableLibraryKernels({modules}, "/app.mjs", {read: () => ({code: calls})})]) {
    assert.ok(full.has("geometryBounds") && !full.has("boxBoundsOnly") && !full.has("ordinaryRadiusOnly"));
  }
  const plain = discover("/* g.center(); ray.intersectObject(g); */ const label = 'box.setFromObject(obj)'; sprite.center.set(1, 2);");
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

test("an imported adapter stays direct while an imported application function retains shared dispatch", async () => {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "f3d-mixed-imports-"));
  const entry = path.join(dir, "main.mjs"), math = path.join(dir, "math.mjs");
  const helper = new URL("./numeric_objects.mjs", import.meta.url).href;
  fs.writeFileSync(math, "export function shift(a,dx){for(let i=0;i<a.length;i++)a[i]+=dx;}", {flag:"wx"});
  fs.writeFileSync(entry, `
    import {registerNumericObject,isNumericObject} from ${JSON.stringify(helper)};
    import {shift} from "./math.mjs";
    export function run(a){registerNumericObject(a);shift(a,2);return isNumericObject(a);}
  `, {flag:"wx"});
  const plugin = numericKernelRollupPlugin();
  const bundle = await rollup({input:entry, plugins:[{
    name:"load-production-witness",
    resolveId(id){if(id===helper)return id;},
    load(id){if(id===helper)return fs.readFileSync(new URL(id),"utf8");},
  }, plugin]});
  try {
    const out = path.join(dir, "out");
    await bundle.write({dir:out, format:"es", entryFileNames:"[name].mjs", chunkFileNames:"[name]-[hash].mjs",
      manualChunks:id=>id===math?"math":id===helper?"witness":undefined});
    const unit = plugin.api.getReport().units.find(row=>row.moduleIds.includes(entry));
    assert.deepEqual(unit.importedCalls.map(site=>site.localName),["shift"]);
    const app = await import(pathToFileURL(path.join(out,"main.mjs")));
    const a = new Float64Array([-2,1]);
    assert.equal(app.run(a),true);
    assert.deepEqual([...a],[0,3]);
  } finally { await bundle.close(); }
});

test("the injected Wasm binding stays intact without excluding an application file of the same name", () => {
  const binding = "file:///pkg/f3d_runtime.js";
  const other = "file:///src/f3d_runtime.js";
  const glue = "export function write(view, buf) { view.set(buf); }";
  const app = "export function step(a) { for (let i = 0; i < a.length; i++) a[i] += 1; }";
  for (const includeLibraryChunks of [false, true]) {
    const plugin = numericKernelRollupPlugin({includeLibraryChunks}, binding);
    plugin.renderStart();
    const transform = (code, modules) => plugin.renderChunk.call({emitFile() {}}, code, {
      name: "runtime", fileName: "f3d_runtime.js", modules, imports: [], importedBindings: {},
    }, {format: "es"});
    assert.ok(transform(glue, {[binding]: {code: glue}}) === null);
    assert.ok(transform(glue + "\n" + app, {[binding]: {}, [other]: {code: app}}) === null);
    assert.ok(transform(glue, {[other]: {code: glue}})?.code.includes("registerNumericDispatch"));
    const mixed = transform(glue + "\n" + app, {[binding]: {code: glue}, [other]: {code: app}});
    assert.ok(mixed.code.includes(glue));
    assert.ok(mixed.code.includes("registerNumericDispatch"));
    assert.equal((mixed.code.match(/= __f3d_numeric_create_\d+\(/g) ?? []).length, 1);
  }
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
  assert.equal(minimalSet.has("eulerUpdates"), false);
  const requested = numericRuntimeModules.graphUrl("\0f3d-euler-update-adapter");
  assert.ok(inferReachableLibraryKernels({ modules: { [requested]: {} } }, minimalPath, reader).has("eulerUpdates"));
  const needsEuler = mod => inferReachableLibraryKernels({ modules: { [minimalUrl]: mod } }, minimalPath, reader).has("eulerUpdates");
  assert.equal(needsEuler({ analysis_complete: false }), true);
  assert.equal(needsEuler({ update_refusals: [{kind: "euler"}] }), false);
  assert.equal(needsEuler({ update_candidates: [{kind: "euler"}] }), true);
  const matrixLoop = { update_candidates: [{kind: "instanced-matrix"}] };
  assert.equal(needsEuler(matrixLoop), true);
  const translation = { update_candidates: [{kind: "instanced-matrix", mode: "translation"}] };
  const withTranslation = extra => inferReachableLibraryKernels({modules: {[minimalUrl]: translation, ...extra}}, minimalPath, reader);
  assert.ok(withTranslation().has("instanceTranslationOnly"));
  assert.ok(withTranslation().has("eulerWitnessesOnly"));
  assert.ok(!withTranslation({[richUrl]: matrixLoop}).has("instanceTranslationOnly"));
  assert.ok(!withTranslation({[richUrl]: {analysis_complete: false}}).has("instanceTranslationOnly"));
  assert.ok(!withTranslation({[requested]: {}}).has("eulerWitnessesOnly"));
  assert.ok(!withTranslation({[richUrl]: {update_candidates: [{kind: "euler"}]}}).has("eulerWitnessesOnly"));
  assert.ok(!withTranslation({[numericRuntimeModules.graphUrl("\0f3d-instanced-matrix-update-adapter")]: {}}).has("instanceTranslationOnly"));
  for (const mod of [matrixLoop, {analysis_complete: false}]) {
    assert.ok(inferReachableLibraryKernels({modules:{[minimalUrl]:mod}}, minimalPath, reader).has("instancedMatrixUpdates"));
  }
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
    "skeletonUpdates",
    "skinnedBounds",
    "animationInterpolants",
    "propertyMixers",
  ]) {
    assert.equal(richSet.has(expected), true, `Expected reachable kernel family ${expected}`);
  }
  assert.equal(richSet.has("instancedMatrixUpdates"), false);
  assert.equal(richSet.has("eulerUpdates"), false);
  assert.equal(richSet.has("instanceBounds"), false, "a box scan does not need the instance sphere kernel");
  const spheres = inferReachableLibraryKernels(
    { modules: { [richUrl]: {}, [minimalUrl]: {} } }, richPath,
    {read: id => id === richUrl ? reader.read(id) : {code: "mesh.computeBoundingSphere();"}},
  );
  assert.ok(spheres.has("instanceBounds"), "mesh construction and sphere updates can live in separate modules");
  assert.equal(spheres.has("boxBoundsOnly"), false);
});

test("marchingCubesRollupPlugin accepts enabledKernels option", () => {
  const plugin = marchingCubesRollupPlugin({ enabledKernels: new Set(["matrixMultiplication"]) });
  assert.equal(plugin.name, "f3d-marching-cubes");
});
