// F3D-06.4 (roa.4): Public state materialization, nested reference identity preservation,
// descriptor/enumeration equivalence, Euler<->Quaternion synchronous _onChange ordering,
// onBeforeRender mutation -> matrixWorld observation, and post-update clone()/toJSON()
// verified differentially against pinned Three.js r186.

import assert from "node:assert/strict";
import { mkdirSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import test from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";

const scriptDir = dirname(fileURLToPath(import.meta.url));
const repoRoot = resolve(scriptDir, "../../..");
const THREE = await import(
  pathToFileURL(join(repoRoot, "upstream/three.js/build/three.module.js")).href
);

// Packed SoA materializer matching F3D-06.4 contract:
// Writes packed f64 fields back into existing public Three.js objects IN PLACE,
// preserving every nested object/array identity (===), data descriptors, and
// synchronous Euler<->Quaternion _onChange invariants.
class PackedTransformMaterializer {
  constructor(objects) {
    this.objects = objects;
    const n = objects.length;
    this.pos = new Float64Array(n * 3);
    this.euler = new Float64Array(n * 3);
    this.scale = new Float64Array(n * 3);
    this.world = new Float64Array(n * 16);
    this.dirty = new Uint8Array(n);
    this.materializationCount = 0;

    for (let i = 0; i < n; i++) {
      const o = objects[i];
      this.pos[i * 3 + 0] = o.position.x;
      this.pos[i * 3 + 1] = o.position.y;
      this.pos[i * 3 + 2] = o.position.z;
      this.euler[i * 3 + 0] = o.rotation.x;
      this.euler[i * 3 + 1] = o.rotation.y;
      this.euler[i * 3 + 2] = o.rotation.z;
      this.scale[i * 3 + 0] = o.scale.x;
      this.scale[i * 3 + 1] = o.scale.y;
      this.scale[i * 3 + 2] = o.scale.z;
    }
  }

  writePackedUpdate(index, px, py, pz, rx, ry, rz, sx, sy, sz) {
    this.pos[index * 3 + 0] = px;
    this.pos[index * 3 + 1] = py;
    this.pos[index * 3 + 2] = pz;
    this.euler[index * 3 + 0] = rx;
    this.euler[index * 3 + 1] = ry;
    this.euler[index * 3 + 2] = rz;
    this.scale[index * 3 + 0] = sx;
    this.scale[index * 3 + 1] = sy;
    this.scale[index * 3 + 2] = sz;
    this.dirty[index] = 1;
  }

  materializeAll() {
    for (let i = 0; i < this.objects.length; i++) {
      if (!this.dirty[i]) continue;
      const o = this.objects[i];
      // Preserve nested identities: mutate existing Vector3/Euler in place.
      o.position.set(this.pos[i * 3 + 0], this.pos[i * 3 + 1], this.pos[i * 3 + 2]);
      // Preserve Euler._onChange -> Quaternion synchronous update and Euler.order!
      o.rotation.set(
        this.euler[i * 3 + 0],
        this.euler[i * 3 + 1],
        this.euler[i * 3 + 2],
        o.rotation.order
      );
      o.scale.set(this.scale[i * 3 + 0], this.scale[i * 3 + 1], this.scale[i * 3 + 2]);
      o.updateMatrix();
      this.dirty[i] = 0;
      this.materializationCount++;
    }
  }

  materializeBeforeExport(root) {
    this.materializeAll();
    root.updateMatrixWorld(true);
  }
}

const evidenceRecords = [];

test("06.4: nested references & plain Array .elements remain === across 1,000 packed updates", () => {
  const cand = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshStandardMaterial());
  const ref = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshStandardMaterial());

  const origPos = cand.position;
  const origQuat = cand.quaternion;
  const origRot = cand.rotation;
  const origScale = cand.scale;
  const origMat = cand.matrix;
  const origMatEl = cand.matrix.elements;
  const origWorld = cand.matrixWorld;
  const origWorldEl = cand.matrixWorld.elements;

  const mat = new PackedTransformMaterializer([cand]);
  for (let i = 0; i < 1000; i++) {
    const t = i * 0.013;
    const px = Math.sin(t) * 4.0;
    const py = Math.cos(t * 1.3) * 2.5;
    const pz = Math.sin(t * 0.7) * 3.0;
    const rx = t * 0.5;
    const ry = t * 0.7;
    const rz = t * 0.3;
    const sx = 1.0 + 0.1 * Math.sin(t);
    const sy = 1.0 + 0.1 * Math.cos(t);
    const sz = 1.0 + 0.05 * Math.sin(t * 2.0);

    mat.writePackedUpdate(0, px, py, pz, rx, ry, rz, sx, sy, sz);
    mat.materializeAll();
    cand.updateMatrixWorld(true);

    ref.position.set(px, py, pz);
    ref.rotation.set(rx, ry, rz, ref.rotation.order);
    ref.scale.set(sx, sy, sz);
    ref.updateMatrixWorld(true);

    assert.strictEqual(cand.position, origPos);
    assert.strictEqual(cand.quaternion, origQuat);
    assert.strictEqual(cand.rotation, origRot);
    assert.strictEqual(cand.scale, origScale);
    assert.strictEqual(cand.matrix, origMat);
    assert.strictEqual(cand.matrix.elements, origMatEl);
    assert.strictEqual(cand.matrixWorld, origWorld);
    assert.strictEqual(cand.matrixWorld.elements, origWorldEl);
    assert.ok(Array.isArray(cand.matrix.elements), "matrix.elements must remain plain Array");
    assert.ok(Array.isArray(cand.matrixWorld.elements), "matrixWorld.elements must remain plain Array");
    assert.deepStrictEqual(cand.matrixWorld.elements, ref.matrixWorld.elements);
  }

  assert.strictEqual(mat.materializationCount, 1000);
  evidenceRecords.push({
    check: "identity_1000_updates",
    passed: true,
    materializations: mat.materializationCount,
  });
});

test("06.4: Object.getOwnPropertyDescriptor, Object.keys, and JSON shape equal pinned r186", () => {
  const cand = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshStandardMaterial());
  const ref = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), new THREE.MeshStandardMaterial());

  const mat = new PackedTransformMaterializer([cand]);
  mat.writePackedUpdate(0, 1, 2, 3, 0.2, 0.4, 0.6, 1.5, 1.5, 1.5);
  mat.materializeAll();

  ref.position.set(1, 2, 3);
  ref.rotation.set(0.2, 0.4, 0.6);
  ref.scale.set(1.5, 1.5, 1.5);
  ref.updateMatrix();

  // Exact own-property descriptor check on canonical Object3D properties (Plan §4.8 / 06.4):
  for (const prop of ["position", "rotation", "quaternion", "scale", "modelViewMatrix", "normalMatrix"]) {
    const dc = Object.getOwnPropertyDescriptor(cand, prop);
    const dr = Object.getOwnPropertyDescriptor(ref, prop);
    assert.strictEqual(dc.writable, dr.writable, `${prop}.writable`);
    assert.strictEqual(dc.enumerable, dr.enumerable, `${prop}.enumerable`);
    assert.strictEqual(dc.configurable, dr.configurable, `${prop}.configurable`);
    assert.strictEqual(typeof dc.get, "undefined", `${prop} must stay data property, not accessor`);
    assert.strictEqual(typeof dc.set, "undefined", `${prop} must stay data property, not accessor`);
  }

  assert.deepStrictEqual(Object.keys(cand), Object.keys(ref));
  assert.strictEqual(cand.position.x, 1);
  assert.strictEqual(cand.position.y, 2);
  assert.strictEqual(cand.position.z, 3);
  evidenceRecords.push({ check: "descriptors_and_enumeration", passed: true });
});

test("06.4: Euler <-> Quaternion synchronous _onChange ordering matches r186 across all 6 EulerOrders", () => {
  const orders = ["XYZ", "YZX", "ZXY", "XZY", "YXZ", "ZYX"];
  for (const order of orders) {
    const cand = new THREE.Object3D();
    const ref = new THREE.Object3D();
    cand.rotation.order = order;
    ref.rotation.order = order;

    const candEvents = [];
    const refEvents = [];
    const origCandQ = cand.quaternion._onChangeCallback;
    const origRefQ = ref.quaternion._onChangeCallback;
    cand.quaternion._onChange(() => {
      candEvents.push(`q:${cand.rotation.order}`);
      origCandQ();
    });
    ref.quaternion._onChange(() => {
      refEvents.push(`q:${ref.rotation.order}`);
      origRefQ();
    });

    const mat = new PackedTransformMaterializer([cand]);
    mat.writePackedUpdate(0, 0, 0, 0, 0.31, -0.77, 1.15, 1, 1, 1);
    mat.materializeAll();
    ref.rotation.set(0.31, -0.77, 1.15, order);

    assert.strictEqual(cand.rotation.order, order);
    assert.deepStrictEqual(cand.quaternion.toArray(), ref.quaternion.toArray());

    // Now write quaternion synchronously -> Euler must update immediately in same order:
    const q = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0.3, 0.8, 0.5).normalize(), 1.1);
    cand.quaternion.copy(q);
    ref.quaternion.copy(q);
    assert.deepStrictEqual(cand.rotation.toArray(), ref.rotation.toArray());
    assert.deepStrictEqual(candEvents, refEvents);
  }
  evidenceRecords.push({ check: "euler_quaternion_sync_all_6_orders", passed: true });
});

test("06.4: onBeforeRender mutation observed synchronously by matrixWorld & post-update clone/toJSON", () => {
  const buildScene = () => {
    const scene = new THREE.Scene();
    scene.name = "H1MaterializationScene";
    const parent = new THREE.Group();
    parent.name = "ParentRig";
    const child = new THREE.Mesh(new THREE.BoxGeometry(2, 2, 2), new THREE.MeshToonMaterial({ color: 0x33aa77 }));
    child.name = "ToonBox";
    parent.add(child);
    scene.add(parent);
    return { scene, parent, child };
  };

  const cand = buildScene();
  const ref = buildScene();

  const mat = new PackedTransformMaterializer([cand.parent, cand.child]);
  mat.writePackedUpdate(0, 5, 0, -2, 0, Math.PI / 4, 0, 1, 1, 1);
  mat.writePackedUpdate(1, 1, 2, 3, 0.25, 0.5, 0, 2, 2, 2);
  mat.materializeAll();

  ref.parent.position.set(5, 0, -2);
  ref.parent.rotation.set(0, Math.PI / 4, 0);
  ref.child.position.set(1, 2, 3);
  ref.child.rotation.set(0.25, 0.5, 0);
  ref.child.scale.set(2, 2, 2);

  // Callback mutates child position during render, followed immediately by updateMatrixWorld read:
  const onBeforeRender = (mesh) => {
    mesh.position.x += 10.5;
    mesh.rotation.y += 0.35;
    mesh.updateMatrixWorld(true);
  };
  cand.parent.updateMatrixWorld(true);
  ref.parent.updateMatrixWorld(true);
  onBeforeRender(cand.child);
  onBeforeRender(ref.child);

  assert.deepStrictEqual(cand.child.matrixWorld.elements, ref.child.matrixWorld.elements);

  // clone() and toJSON() MUST observe the latest materialized state (never initial captured zeros!):
  mat.materializeBeforeExport(cand.scene);
  ref.scene.updateMatrixWorld(true);

  const candClone = cand.child.clone();
  const refClone = ref.child.clone();
  assert.deepStrictEqual(candClone.position.toArray(), refClone.position.toArray());
  assert.deepStrictEqual(candClone.quaternion.toArray(), refClone.quaternion.toArray());
  assert.deepStrictEqual(candClone.matrix.elements, refClone.matrix.elements);

  const candJson = cand.scene.toJSON();
  const refJson = ref.scene.toJSON();
  const candChildObj = candJson.object.children[0].children[0];
  const refChildObj = refJson.object.children[0].children[0];
  assert.deepStrictEqual(candChildObj.matrix, refChildObj.matrix);
  // Prove exported matrix is NOT the initial identity matrix:
  assert.notDeepStrictEqual(candChildObj.matrix, [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]);

  evidenceRecords.push({
    check: "onBeforeRender_and_clone_toJSON",
    passed: true,
    exported_child_matrix: candChildObj.matrix,
  });

  // Archive evidence under evidence/06.4/
  const evDir = join(repoRoot, "evidence/06.4");
  mkdirSync(evDir, { recursive: true });
  writeFileSync(
    join(evDir, "materialization_verification.json"),
    JSON.stringify(
      {
        bead_id: "f3d-06-packed-transforms-materialization-roa.4",
        upstream_release: "r186",
        upstream_commit: "148ef33ecb6d2502ff796d4554abd1549c95d519",
        node_version: process.version,
        checks: evidenceRecords,
        all_passed: evidenceRecords.every((r) => r.passed),
      },
      null,
      2
    ) + "\n",
    "utf-8"
  );
});
