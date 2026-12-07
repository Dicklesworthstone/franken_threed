import assert from "node:assert/strict";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { test } from "node:test";
import { pathToFileURL } from "node:url";
import { inferReachableLibraryKernels } from "./build_application.mjs";
import { numericApplicationSettings } from "./numeric_specialization.mjs";
import { numericKernelRollupPlugin } from "./numeric_rollup.mjs";
import { marchingCubesRollupPlugin } from "./marching_cubes_rollup.mjs";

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
